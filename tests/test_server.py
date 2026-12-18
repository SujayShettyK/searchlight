"""Server wiring test: a fake Twilio ConversationRelay session against the real
FastAPI app, with a fake LLM. Checks setup -> prompt -> streamed reply -> hang-up ->
extraction -> search update."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from searchlight.engine.case import Place
from searchlight.geo.graph import StreetGraph
from searchlight.live.agent import CallReport
from searchlight.live.limits import LimitConfig
from searchlight.sim.runner import IncidentConfig

from .test_agent import FakeGenAI, read


def _recv(ws: Any, timeout: float = 10.0) -> str:
    """receive_text with a deadline, so a silent agent fails the test instead of hanging."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return str(ex.submit(ws.receive_text).result(timeout=timeout))


@pytest.fixture()
def town(tmp_path: Path) -> Path:
    g = StreetGraph.grid(15, 15, 80.0)
    d = tmp_path / "town"
    d.mkdir()
    g.save(d / "graph.npz")
    rng = np.random.default_rng(0)
    places = [
        {
            "place_id": i,
            "name": f"Shop {i}",
            "category": "convenience",
            "xy": [float(x) for x in g.node_xy[n]],
            "phone": f"+1555{i:07d}",
            "radius_m": 35.0,
            "p_answer": 0.9,
            "p_camera": 0.5,
        }
        for i, n in enumerate(rng.choice(g.n_nodes, 40, replace=False))
    ]
    (d / "places.json").write_text(json.dumps(places))
    (d / "meta.json").write_text(
        json.dumps(
            {
                "name": "grid",
                "center_lat": 37.75,
                "center_lon": -122.42,
                "dist_m": 600,
                "crs": "EPSG:32610",
            }
        )
    )
    return d


def test_relay_call_updates_search(town: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCHLIGHT_TOWN", str(town))
    monkeypatch.setenv("SEARCHLIGHT_VALIDATE_TWILIO", "0")
    monkeypatch.setenv("SEARCHLIGHT_GEMINI_MODEL", "test-model")
    import importlib

    import searchlight.live.server as server

    importlib.reload(server)  # pick up env-dependent Settings defaults
    report = CallReport(
        reached_person=True,
        saw_person="yes",
        minutes_ago=5,
        heading="north",
        top_color="blue",
        will_watch=True,
        summary="Saw him 5 min ago going north",
    )
    llm = FakeGenAI([read(saw="yes", minutes_ago=10)], report)

    with TestClient(server.app) as client:
        st = server.state()
        st.llm = llm  # type: ignore[assignment]
        d = client.post("/api/demo", json={"seed": 3, "speed": 1}).json()
        sid = d["search_id"]
        search = st.searches[sid]
        place: Place = st.places[5]
        n_reports = len(search.case.reports)

        with client.websocket_connect("/twilio/relay") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "setup",
                        "sessionId": "VX1",
                        "callSid": "CA1",
                        "from": "+1",
                        "to": "+2",
                        "direction": "outbound-api",
                        "customParameters": {"search_id": sid, "place_id": str(place.place_id)},
                    }
                )
            )
            ws.send_text(
                json.dumps(
                    {
                        "type": "prompt",
                        "voicePrompt": "Hello, Shop 5.",
                        "lang": "en-US",
                        "last": True,
                    }
                )
            )
            opener = json.loads(_recv(ws))
            assert opener["token"].startswith("Hello, this is an automated missing-person alert")
            ws.send_text(
                json.dumps(
                    {
                        "type": "prompt",
                        "voicePrompt": "Yes, ten minutes ago.",
                        "lang": "en-US",
                        "last": True,
                    }
                )
            )
            nxt = json.loads(_recv(ws))
            # The time is known, so the script asks the next open question only.
            assert nxt["token"].startswith("Which way") and nxt["last"] is True

        for _ in range(100):  # extraction runs after hang-up, then updates the search
            if len(search.case.reports) > n_reports:
                break
            time.sleep(0.05)
        assert any(
            "response_schema" in str(c["config"]) or getattr(c["config"], "response_schema", None)
            for c in llm.calls
        ), "post-call extraction should run"
        assert len(search.case.reports) > n_reports, "the sighting should reach the engine"
        r = client.get(f"/api/searches/{sid}").json()
        assert any("sighting" in e["kind"] for e in r["log"])
        search.stop()


def test_family_profile_and_one_tap_start(
    town: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEARCHLIGHT_TOWN", str(town))
    monkeypatch.setenv("SEARCHLIGHT_VALIDATE_TWILIO", "0")
    monkeypatch.setenv("SEARCHLIGHT_DATA", str(tmp_path / "profiles"))
    import importlib

    import searchlight.live.server as server

    importlib.reload(server)
    with TestClient(server.app) as client:
        st = server.state()
        lon, lat = st.to_lonlat.transform(*st.graph.node_xy[100])
        lon2, lat2 = st.to_lonlat.transform(*st.graph.node_xy[200])
        profile = {
            "name": "Harold",
            "age": 81,
            "sex": "male",
            "walking_aid": "cane",
            "places": [
                {"label": "Home", "lat": lat, "lon": lon},
                {"label": "Old workplace", "lat": lat2, "lon": lon2},
            ],
        }
        r = client.post(
            "/api/profiles",
            data={"profile": json.dumps(profile)},
            files={"photo": ("h.jpg", b"\xff\xd8\xff fake jpeg", "image/jpeg")},
        )
        assert r.status_code == 200, r.text
        pid = r.json()["profile_id"]
        got = client.get(f"/api/profiles/{pid}").json()
        assert got["name"] == "Harold" and got["has_photo"] and len(got["places"]) == 2
        assert client.get(f"/api/profiles/{pid}/photo").content.startswith(b"\xff\xd8")

        bad = client.post(
            f"/api/profiles/{pid}/start", json={"last_seen_lat": 51.5, "last_seen_lon": -0.12}
        )
        assert bad.status_code == 422  # outside the map

        r = client.post(
            f"/api/profiles/{pid}/start",
            json={
                "last_seen_lat": lat,
                "last_seen_lon": lon,
                "minutes_ago": 3,
                "wearing": {"top_color": "blue", "headwear": "cap"},
                "speed": 1,
            },
        )
        assert r.status_code == 200, r.text
        search = st.searches[r.json()["search_id"]]
        assert search.person and search.person["name"] == "Harold"
        assert "blue" in search.person["description"] and "cane" in search.person["description"]
        assert len(search.case.setup.familiar_places_xy) == 2
        assert search.case.setup.description.attrs["age_band"] == "75_plus"
        search.stop()
        assert client.get("/api/profiles/not-a-real-id").status_code == 404


def test_trial_mode_turn_by_turn_call(town: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Twilio trial: <Gather speech> -> same Gemini agent -> <Say>, then hang-up and
    extraction feed the engine."""
    monkeypatch.setenv("SEARCHLIGHT_TOWN", str(town))
    monkeypatch.setenv("SEARCHLIGHT_VALIDATE_TWILIO", "0")
    monkeypatch.setenv("SEARCHLIGHT_TWILIO_TRIAL", "1")
    monkeypatch.setenv("PUBLIC_URL", "https://example.test")
    monkeypatch.setenv("SEARCHLIGHT_GEMINI_MODEL", "test-model")
    import importlib

    import searchlight.live.server as server

    importlib.reload(server)
    report = CallReport(
        reached_person=True,
        saw_person="yes",
        minutes_ago=4,
        heading="west",
        summary="Saw him 4 min ago heading west",
    )
    llm = FakeGenAI([read(saw="yes", minutes_ago=4, heading="west", still_in_sight=False)], report)
    with TestClient(server.app) as client:
        st = server.state()
        st.llm = llm  # type: ignore[assignment]
        sid = client.post("/api/demo", json={"seed": 3, "speed": 1}).json()["search_id"]
        search = st.searches[sid]
        pid = 5
        n_reports = len(search.case.reports)

        r = client.post(f"/twilio/trial/answer/{sid}/{pid}", data={"CallSid": "CA9"})
        assert "<Gather" in r.text and 'input="speech"' in r.text and "<Say" not in r.text

        r = client.post(
            f"/twilio/trial/turn/{sid}/{pid}", data={"CallSid": "CA9", "SpeechResult": "Hello?"}
        )
        assert "<Say" in r.text and "automated missing-person alert" in r.text
        assert llm.calls == []  # the opener costs no model call
        assert "<Gather" in r.text and "<Hangup" not in r.text
        # Listening starts the moment our voice stops; answers may pause mid-sentence.
        assert r.text.index("<Gather") < r.text.index("<Say") < r.text.index("</Gather>")
        assert 'speechModel="deepgram_nova-3"' in r.text and 'speechTimeout="2"' in r.text
        assert '"auto"' not in r.text and "minutes ago" in r.text  # hints

        # A missed answer is asked again once, without a model call.
        r = client.post(f"/twilio/trial/turn/{sid}/{pid}", data={"CallSid": "CA9"})
        assert "say it again" in r.text and "<Gather" in r.text and "<Hangup" not in r.text
        assert llm.calls == []
        live = search._call_frame()  # what the dashboard shows during the call
        assert live is not None and live["place_id"] == pid and not live["ended"]
        assert live["lines"][0] == ["them", "Hello?"]
        assert "automated missing-person alert" in live["lines"][1][1]
        assert live["lines"][2] == ["us", "Sorry, I didn't catch that. Could you say it again?"]

        r = client.post(
            f"/twilio/trial/turn/{sid}/{pid}",
            data={
                "CallSid": "CA9",
                "SpeechResult": "Yes, an old man went west about four minutes ago.",
            },
        )
        assert "Goodbye" in r.text and "<Hangup/>" in r.text

        client.post(
            f"/twilio/trial/status/{sid}/{pid}", data={"CallSid": "CA9", "CallStatus": "completed"}
        )
        for _ in range(100):
            if len(search.case.reports) > n_reports:
                break
            time.sleep(0.05)
        assert len(search.case.reports) > n_reports, "the sighting should reach the engine"
        for _ in range(100):
            if (search._call_frame() or {}).get("summary"):
                break
            time.sleep(0.05)
        live = search._call_frame()
        assert live is not None and live["ended"] and live["saw"] is True
        assert live["summary"] == "Saw him 4 min ago heading west"
        # Calls are capped in length.
        st.limits = LimitConfig(max_call_s=0.0)
        r = client.post(
            f"/twilio/trial/turn/{sid}/{pid}", data={"CallSid": "CA10", "SpeechResult": "Hello?"}
        )
        assert "<Hangup/>" in r.text and "end the call" in r.text
        search.stop()


def test_demo_story_ring_timing_hint_and_decline(
    town: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start screen's story, the judge's call ringing on the second wave with what
    the judge (as the clerk) would know, and declining it."""
    import importlib

    import searchlight.live.server as server

    for k, val in {
        "SEARCHLIGHT_TOWN": str(town),
        "SEARCHLIGHT_VALIDATE_TWILIO": "0",
        "PUBLIC_URL": "https://example.test",
        "TWILIO_ACCOUNT_SID": "AC" + "0" * 32,
        "TWILIO_AUTH_TOKEN": "t" * 32,
        "TWILIO_API_KEY": "SK" + "1" * 32,
        "TWILIO_API_SECRET": "s" * 32,
        "TWILIO_TWIML_APP_SID": "AP" + "2" * 32,
        "SEARCHLIGHT_GEMINI_MODEL": "test-model",
    }.items():
        monkeypatch.setenv(k, val)
    importlib.reload(server)
    assert server.compass(0.0) == "east" and server.compass(np.pi / 2) == "north"
    assert server.compass(-np.pi / 2) == "south" and server.compass(3.0) == "west"
    with TestClient(server.app) as client:
        st = server.state()
        story = client.get("/api/demo/story", params={"seed": 3}).json()
        assert story["name"] in ("Harold", "Margaret") and story["minutes_missing"] == 20
        assert "jacket" in story["description"] and len(story["last_seen_at"]) == 2
        assert story["last_seen"].startswith("near ") and story["condition"].endswith("dementia.")
        child = client.get("/api/demo/story", params={"seed": 3, "story": "autism_child"}).json()
        assert child["name"] in ("Leo", "Maya") and child["minutes_missing"] == 10
        assert "hoodie" in child["description"] and "autistic" in child["condition"]
        c = client.post("/api/demo", json={"seed": 3, "speed": 1, "story": "autism_child"}).json()
        kid = st.searches[c["search_id"]]
        kid.stop()
        assert (
            kid.person is not None
            and kid.person["kind"] == "autism_child"
            and st.briefs[c["search_id"]]["kind"] == ("autism_child")
        )
        assert kid.case.pf.motion.params.speed_median_mps == 1.15  # the child's walking prior

        d = client.post("/api/demo", json={"seed": 3, "speed": 1, "browser": True}).json()
        search = st.searches[d["search_id"]]
        search.stop()
        pid = d["judge_place"]
        t0 = IncidentConfig().report_delay_s
        assert search.pinned == [pid] and search.pin_at == t0 + 60.0
        assert search.judge is not None and search.judge["place_id"] == pid

        # Held back from the first wave even if the planner would pick it.
        search.pinned, search._next_plan = [pid], t0

        def plan_judge_first(k: int, busy: Any = None, max_radius_m: Any = None) -> list[Any]:
            return [SimpleNamespace(place_id=pid, p_detect_any=0.05, gain=0.05)]

        monkeypatch.setattr(search.case, "plan", plan_judge_first)
        assert pid not in [p.place_id for p, _ in search._plan(t0 + 30.0)]
        assert pid not in search.calls
        assert search._plan(t0 + 90.0)[0][0].place_id == pid

        pass_t = search.judge["pass_t"]
        if pass_t is not None:
            hint = server.judge_hint(search, pid, pass_t + 300.0)
            assert hint == {"passed": True, "minutes_ago": 5, "heading": search.judge["heading"]}
            assert server.judge_hint(search, pid, pass_t - 60.0) == {"passed": False}
        assert server.judge_hint(search, pid + 1, t0) == {}

        search.incoming = {"place_id": pid, "name": "x"}
        search.clock.set_speed(1.0)
        search.demo_speed = 10.0
        sid = d["search_id"]
        assert client.post(f"/api/searches/{sid}/decline", json={"place_id": pid + 1}).json() == {
            "declined": False
        }
        assert client.post(f"/api/searches/{sid}/decline", json={"place_id": pid}).json() == {
            "declined": True
        }
        assert st.searches[sid].incoming is None and search.clock.speed == 10.0


def test_browser_call_token_and_webhook(town: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    import jwt as pyjwt

    import searchlight.live.server as server

    for k, val in {
        "SEARCHLIGHT_TOWN": str(town),
        "SEARCHLIGHT_VALIDATE_TWILIO": "0",
        "PUBLIC_URL": "https://example.test",
        "TWILIO_ACCOUNT_SID": "AC" + "0" * 32,
        "TWILIO_AUTH_TOKEN": "t" * 32,
        "TWILIO_API_KEY": "SK" + "1" * 32,
        "TWILIO_API_SECRET": "s" * 32,
        "TWILIO_TWIML_APP_SID": "AP" + "2" * 32,
        "SEARCHLIGHT_GEMINI_MODEL": "test-model",
    }.items():
        monkeypatch.setenv(k, val)
    for trial in ("1", "0"):
        monkeypatch.setenv("SEARCHLIGHT_TWILIO_TRIAL", trial)
        importlib.reload(server)
        with TestClient(server.app) as client:
            st = server.state()
            st.llm = FakeGenAI()  # type: ignore[assignment]
            assert client.get("/healthz").json()["browser_calls"] is True
            d = client.post("/api/demo", json={"seed": 3, "speed": 1, "browser": True}).json()
            assert d["browser_call"] is True
            search = st.searches[d["search_id"]]
            pid = d["judge_place"]
            # No token unless this search's call is ringing: tokens can't be farmed.
            r = client.get("/api/voice/token", params={"search": d["search_id"]})
            assert r.status_code == 409
            search.incoming = {"place_id": pid, "name": "x"}
            tok = client.get("/api/voice/token", params={"search": d["search_id"]}).json()["token"]
            claims = pyjwt.decode(tok, "s" * 32, algorithms=["HS256"])
            voice = claims["grants"]["voice"]
            assert voice["outgoing"]["application_sid"] == "AP" + "2" * 32
            assert claims["exp"] - time.time() <= 905  # short-lived: 15 minutes
            r = client.post(
                "/twilio/client",
                data={"CallSid": "CA1", "search_id": d["search_id"], "place_id": str(pid)},
            )
            # Read through the dict: mypy narrowed `search.incoming` at the assignment above.
            assert st.searches[d["search_id"]].incoming is None
            if trial == "1":
                assert "<Gather" in r.text and 'input="speech"' in r.text
            else:
                assert (
                    "<ConversationRelay" in r.text and "wss://example.test/twilio/relay" in r.text
                )
            bad = client.post(
                "/twilio/client", data={"CallSid": "CA2", "search_id": "nope", "place_id": "1"}
            )
            assert "<Hangup/>" in bad.text
            search.stop()


def test_public_limits(town: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A public link must not be able to run up the bill: phone ringing off, searches
    per visitor and at once capped, and the judge's shop simulated once the day's call
    budget is spent."""
    import importlib

    import searchlight.live.server as server
    from searchlight.live.orchestrator import SimDialer

    for k, val in {
        "SEARCHLIGHT_TOWN": str(town),
        "SEARCHLIGHT_VALIDATE_TWILIO": "0",
        "PUBLIC_URL": "https://example.test",
        "TWILIO_ACCOUNT_SID": "AC" + "0" * 32,
        "TWILIO_AUTH_TOKEN": "t" * 32,
        "TWILIO_API_KEY": "SK" + "1" * 32,
        "TWILIO_API_SECRET": "s" * 32,
        "TWILIO_TWIML_APP_SID": "AP" + "2" * 32,
        "SEARCHLIGHT_SEARCHES_PER_VISITOR_PER_HOUR": "2",
        "SEARCHLIGHT_REAL_CALLS_PER_DAY": "0",
    }.items():
        monkeypatch.setenv(k, val)
    importlib.reload(server)
    with TestClient(server.app) as client:
        st = server.state()
        r = client.post("/api/demo", json={"seed": 3, "judge_phone": "+14155550100"})
        assert r.status_code == 403
        ids = []
        for _ in range(2):
            d = client.post("/api/demo", json={"seed": 3, "speed": 1, "browser": True}).json()
            ids.append(d["search_id"])
        r = client.post("/api/demo", json={"seed": 3, "speed": 1, "browser": True})
        assert r.status_code == 429
        search = st.searches[ids[0]]
        judge = search.case.places[search.pinned[0]]
        assert isinstance(search.dialer_for(judge), SimDialer)  # no budget left today
        for sid in ids:
            st.searches[sid].stop()


def test_limit_helpers() -> None:
    from searchlight.live.limits import DailyBudget, LimitConfig, SlidingWindow, client_ip

    w = SlidingWindow(2, window_s=60)
    assert w.allow("a", 0) and w.allow("a", 1) and not w.allow("a", 2) and w.allow("b", 2)
    assert w.allow("a", 61)  # the first hit has left the window
    b = DailyBudget(calls_per_day=1, tokens_per_day=100)
    assert b.can_call()
    b.note_call()
    assert not b.can_call()
    b.day = "2000-01-01"  # a new day resets the budget
    assert b.can_call()
    # Behind one proxy, only the entry it appended is trusted (the rest can be forged).
    hdr = {"x-forwarded-for": "6.6.6.6, 203.0.113.9"}
    assert client_ip(hdr, "10.0.0.1", proxy_hops=1) == "203.0.113.9"
    assert client_ip(hdr, "10.0.0.1", proxy_hops=0) == "10.0.0.1"
    assert LimitConfig.from_env().max_call_s == 180.0


def test_case_number_is_four_spoken_digits() -> None:
    from searchlight.live.server import spoken_case_number

    ref = spoken_case_number("851b6c0c")
    assert ref == spoken_case_number("851b6c0c")
    assert len(ref.split()) == 4 and all(d.isdigit() for d in ref.split())


def test_relay_call_asks_again_after_silence_then_ends_politely(
    town: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ConversationRelay sends nothing on a quiet line: an answer its speech recognition
    missed must not leave the call silent (seen on a real call, 17 Dec 2026)."""
    monkeypatch.setenv("SEARCHLIGHT_TOWN", str(town))
    monkeypatch.setenv("SEARCHLIGHT_VALIDATE_TWILIO", "0")
    monkeypatch.setenv("SEARCHLIGHT_GEMINI_MODEL", "test-model")
    import importlib

    import searchlight.live.server as server

    importlib.reload(server)
    monkeypatch.setattr(server, "LISTEN_FOR_S", 0.3)
    monkeypatch.setattr(server, "SPOKEN_WORDS_PER_S", 1000.0)
    with TestClient(server.app) as client:
        st = server.state()
        st.llm = FakeGenAI([])  # type: ignore[assignment]
        sid = client.post("/api/demo", json={"seed": 3, "speed": 1}).json()["search_id"]
        with client.websocket_connect("/twilio/relay") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "setup",
                        "sessionId": "VX1",
                        "callSid": "CA9",
                        "from": "+1",
                        "to": "+2",
                        "direction": "outbound-api",
                        "customParameters": {
                            "search_id": sid,
                            "place_id": str(st.places[5].place_id),
                        },
                    }
                )
            )
            ws.send_text(
                json.dumps(
                    {"type": "prompt", "voicePrompt": "Hello?", "lang": "en-US", "last": True}
                )
            )
            assert json.loads(_recv(ws))["token"].startswith("Hello, this is an automated")
            # Nothing is heard: ask once more, then say goodbye.
            assert json.loads(_recv(ws, 5))["token"] == server.SAY_AGAIN["en"]
            assert json.loads(_recv(ws, 5))["token"].endswith("Goodbye.")


def test_a_number_twilio_refuses_shows_a_notice_and_the_search_goes_on(
    town: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from twilio.base.exceptions import TwilioRestException

    monkeypatch.setenv("SEARCHLIGHT_TOWN", str(town))
    monkeypatch.setenv("SEARCHLIGHT_VALIDATE_TWILIO", "0")
    import importlib

    import searchlight.live.server as server

    importlib.reload(server)

    def refuse(**kw: Any) -> Any:  # a country the account may not call
        raise TwilioRestException(400, "/Calls", "Account not authorized to call", code=21215)

    with TestClient(server.app) as client:
        st = server.state()
        st.twilio = SimpleNamespace(calls=SimpleNamespace(create=refuse))  # type: ignore[assignment]
        sid = client.post("/api/demo", json={"seed": 3, "speed": 1}).json()["search_id"]
        search = st.searches[sid]
        assert client.portal is not None
        client.portal.call(server.TwilioDialer(st, "+14165550100").dial, search, st.places[5], 0.0)
        assert search.error is None
        frame = client.get(f"/api/searches/{sid}").json()
        assert frame["notice"]["main"] == "We can't call your country code from this demo."
        assert "leave the number empty" in frame["notice"]["sub"]
        search.stop()
