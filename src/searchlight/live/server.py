"""Searchlight web server: Twilio webhooks, the ConversationRelay WebSocket, and the
live dashboard.

Run locally::

    uv run uvicorn searchlight.live.server:app --port 8080

Environment:
    PUBLIC_URL            https URL Twilio can reach (e.g. a tunnel); required for calls
    TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER
    SEARCHLIGHT_TOWN      town directory (default data/towns/sf_big)
    SEARCHLIGHT_VERTEX_PROJECT, SEARCHLIGHT_GEMINI_MODEL   Gemini on Vertex AI (see live/llm.py)
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import quoteattr

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from pyproj import Transformer
from starlette.datastructures import UploadFile  # what request.form() returns
from twilio.base.exceptions import TwilioRestException
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.request_validator import RequestValidator
from twilio.rest import Client as TwilioClient

from searchlight.engine.case import CallOutcome, CaseSetup, Place, SearchCase
from searchlight.engine.filter import FilterConfig
from searchlight.engine.subjects import DEMENTIA, SUBJECTS, SubjectModel
from searchlight.geo.graph import StreetGraph
from searchlight.geo.osm import TownMeta, load_attractors, load_town
from searchlight.live import profiles, relay
from searchlight.live.agent import (
    DEMENTIA_CONDITION,
    SILENCE,
    CallAgent,
    CallBrief,
    extract_report,
)
from searchlight.live.bridge import report_to_outcome
from searchlight.live.limits import DailyBudget, LimitConfig, SlidingWindow, client_ip
from searchlight.live.llm import Client, LLMConfigError, make_client
from searchlight.live.orchestrator import (
    CallStatus,
    Clock,
    Dialer,
    LiveSearch,
    SimDialer,
)
from searchlight.live.profiles import Profile, Wearing
from searchlight.sim.officers import Unit
from searchlight.sim.runner import IncidentConfig, make_incident
from searchlight.sim.truth import Trajectory, TruthParams, simulate_truth
from searchlight.sim.world import World

log = logging.getLogger("searchlight")
if not log.handlers:  # uvicorn logs at warning; our own call and search events still show
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
if not log.handlers:  # uvicorn configures only its own loggers; ours go to stderr
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
STATIC = Path(__file__).parent / "static"


@dataclass(frozen=True)
class Settings:
    public_url: str = os.environ.get("PUBLIC_URL", "").rstrip("/")
    twilio_sid: str = os.environ.get("TWILIO_ACCOUNT_SID", "")
    twilio_token: str = os.environ.get("TWILIO_AUTH_TOKEN", "")
    twilio_from: str = os.environ.get("TWILIO_FROM_NUMBER", "")
    town: str = os.environ.get("SEARCHLIGHT_TOWN", "data/towns/sf_big")
    agency: str = os.environ.get("SEARCHLIGHT_AGENCY", "the Searchlight demonstration team")
    validate_twilio: bool = os.environ.get("SEARCHLIGHT_VALIDATE_TWILIO", "1") == "1"
    # Twilio trial accounts block ConversationRelay and <Stream>. In trial mode calls use
    # <Gather input="speech"> + <Say> turn by turn with the same agent (testing only).
    twilio_trial: bool = os.environ.get("SEARCHLIGHT_TWILIO_TRIAL", "0") == "1"
    # Browser calls (Twilio Voice JavaScript SDK -> TwiML App): judges answer the AI in
    # the dashboard, no phone number needed.
    twilio_api_key: str = os.environ.get("TWILIO_API_KEY", "")
    twilio_api_secret: str = os.environ.get("TWILIO_API_SECRET", "")
    twiml_app_sid: str = os.environ.get("TWILIO_TWIML_APP_SID", "")
    # Ringing a phone number a visitor typed in costs money and could be abused, so on
    # a public server it is off unless explicitly allowed.
    allow_phone_calls: bool = os.environ.get("SEARCHLIGHT_ALLOW_PHONE_CALLS", "0") == "1"

    @property
    def calls_enabled(self) -> bool:
        return bool(self.public_url and self.twilio_sid and self.twilio_token and self.twilio_from)

    @property
    def browser_calls_enabled(self) -> bool:
        return bool(
            self.public_url
            and self.twilio_sid
            and self.twilio_token
            and self.twilio_api_key
            and self.twilio_api_secret
            and self.twiml_app_sid
        )


@dataclass
class ActiveCall:
    search_id: str
    place_id: int
    agent: CallAgent | None = None
    ws: WebSocket | None = None
    outbox: list[dict[str, Any]] = field(default_factory=list)  # trial mode
    lang: str = "en-US"  # trial mode
    started: float = field(default_factory=time.monotonic)
    silences: int = 0  # trial mode: consecutive turns with no speech heard
    heard_at: float | None = None  # when the person's last turn arrived (relay)
    reply_ms: list[int] = field(default_factory=list)  # turn -> our first words
    watch: asyncio.Task[None] | None = None  # relay: re-asks if no answer comes (watch_silence)


@dataclass
class State:
    settings: Settings
    graph: StreetGraph
    places: list[Place]
    meta: TownMeta
    to_lonlat: Transformer
    from_lonlat: Transformer
    llm: Client | None
    twilio: TwilioClient | None
    searches: dict[str, LiveSearch] = field(default_factory=dict)
    tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict)
    calls: dict[str, ActiveCall] = field(default_factory=dict)  # by CallSid
    briefs: dict[str, dict[str, Any]] = field(default_factory=dict)  # search -> brief fields
    attractors: dict[str, tuple[tuple[int, ...], ...]] = field(default_factory=dict)
    background: set[asyncio.Task[None]] = field(default_factory=set)
    limits: LimitConfig = field(default_factory=LimitConfig.from_env)
    search_rate: SlidingWindow = field(default_factory=lambda: SlidingWindow(0))
    token_rate: SlidingWindow = field(default_factory=lambda: SlidingWindow(0))
    profile_rate: SlidingWindow = field(default_factory=lambda: SlidingWindow(0))
    budget: DailyBudget = field(default_factory=lambda: DailyBudget(0, 0))

    def __post_init__(self) -> None:
        lim = self.limits
        self.search_rate = SlidingWindow(lim.searches_per_visitor_per_hour)
        self.token_rate = SlidingWindow(lim.tokens_per_visitor_per_hour)
        self.profile_rate = SlidingWindow(lim.profiles_per_visitor_per_hour)
        self.budget = DailyBudget(lim.real_calls_per_day, lim.llm_tokens_per_day)
        self.ring_rate = SlidingWindow(lim.rings_per_number_per_day, 86400.0)

    def visitor(self, request: Request) -> str:
        peer = request.client.host if request.client else None
        return client_ip(dict(request.headers), peer, self.limits.proxy_hops)

    def admit(self, request: Request, judge_phone: str | None) -> None:
        """Refuse a new search that would break a limit (see live/limits.py)."""
        if judge_phone and not self.settings.allow_phone_calls:
            raise HTTPException(403, "Ringing a phone is turned off on this server.")
        if judge_phone and not E164.fullmatch(judge_phone):
            raise HTTPException(
                400, "Enter the number with its country code, for example +1 415 555 0100."
            )
        active = sum(1 for t in self.tasks.values() if not t.done())
        if active >= self.limits.max_active_searches:
            raise HTTPException(503, "The demo is busy right now. Please try again in a minute.")
        if not self.search_rate.allow(self.visitor(request)):
            raise HTTPException(
                429, "You've started several searches recently. Please try again later."
            )
        if judge_phone and not self.ring_rate.allow(judge_phone):
            raise HTTPException(
                429,
                "That number has been called several times today. Please answer in the "
                "browser instead, or try again tomorrow.",
            )


STATE: State | None = None


def state() -> State:
    if STATE is None:
        raise RuntimeError("server not started")
    return STATE


@asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    global STATE
    s = Settings()
    graph, places, meta = load_town(s.town)
    tw = TwilioClient(s.twilio_sid, s.twilio_token) if s.twilio_sid and s.twilio_token else None
    llm: Client | None
    try:
        llm = make_client()
    except LLMConfigError:
        llm = None
    to_lonlat = Transformer.from_crs(meta.crs, "EPSG:4326", always_xy=True)
    from_lonlat = Transformer.from_crs("EPSG:4326", meta.crs, always_xy=True)
    STATE = State(s, graph, places, meta, to_lonlat, from_lonlat, llm, tw)
    STATE.attractors = load_attractors(s.town)
    log.info(
        "town %s: %d places; live calls %s",
        meta.name,
        len(places),
        "enabled" if s.calls_enabled else "disabled",
    )
    yield
    for t in STATE.tasks.values():
        t.cancel()


app = FastAPI(title="Searchlight", lifespan=lifespan)


# ---------------------------------------------------------------------------- dialers
# Twilio refuses numbers in countries the account may not call (geographic permissions).
_GEO_REFUSED = {21215, 21216, 13227}


def cant_call(code: int | None) -> dict[str, str]:
    """What the page says when Twilio won't place the call to the judge's number."""
    if code in _GEO_REFUSED:
        main = "We can't call your country code from this demo."
    else:
        main = "We couldn't call that number."
    sub = (
        "The search goes on without your call. To take part, press Restart and leave "
        "the number empty to answer in this browser."
    )
    return {"main": main, "sub": sub}


async def place_call(st: State, search: LiveSearch, pid: int, **kw: Any) -> Any | None:
    """Ask Twilio to place a call. If it refuses the number, tell the judge on the page
    and go on as if nobody answered, rather than stopping the search."""
    assert st.twilio is not None
    try:
        return await asyncio.to_thread(st.twilio.calls.create, **kw)
    except TwilioRestException as e:
        log.warning("could not call the judge's number: Twilio error %s", e.code)
        search.notice = {"t": round(search.clock.now()), **cant_call(e.code)}
        no_answer = CallOutcome(pid, search.clock.now(), answered=False)
        await search.submit(search.on_outcome, no_answer)
        return None


class TwilioDialer:
    """Places a real outbound call whose audio is bridged to a ``CallAgent``."""

    def __init__(self, st: State, to_number: str) -> None:
        self.st, self.to = st, to_number

    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None:
        st, base = self.st, self.st.settings.public_url
        sid, pid = search.search_id, place.place_id
        st.budget.note_call()
        call = await place_call(
            st,
            search,
            pid,
            to=self.to,
            from_=st.settings.twilio_from,
            url=f"{base}/twilio/answer/{sid}/{pid}",
            method="POST",
            status_callback=f"{base}/twilio/status/{sid}/{pid}",
            status_callback_event=["answered", "completed"],
            machine_detection="DetectMessageEnd",
            machine_detection_timeout=45,
            async_amd="true",
            async_amd_status_callback=f"{base}/twilio/amd/{sid}/{pid}",
            async_amd_status_callback_method="POST",
            timeout=25,
        )
        if call is None:
            return
        st.calls[str(call.sid)] = ActiveCall(sid, pid)
        search.clock.set_speed(1.0)  # real person involved: run the case clock in real time


class TrialDialer:
    """Trial-account dialer: the call is driven turn by turn by /twilio/trial/* webhooks
    (speech recognition by Twilio, reply by the same Gemini agent, spoken with <Say>)."""

    def __init__(self, st: State, to_number: str) -> None:
        self.st, self.to = st, to_number

    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None:
        st, base = self.st, self.st.settings.public_url
        sid, pid = search.search_id, place.place_id
        st.budget.note_call()
        call = await place_call(
            st,
            search,
            pid,
            to=self.to,
            from_=st.settings.twilio_from,
            url=f"{base}/twilio/trial/answer/{sid}/{pid}",
            method="POST",
            status_callback=f"{base}/twilio/trial/status/{sid}/{pid}",
            status_callback_event=["completed"],
            timeout=25,
        )
        if call is None:
            return
        st.calls[str(call.sid)] = ActiveCall(sid, pid)
        search.clock.set_speed(1.0)


class BrowserDialer:
    """The judge takes the call in the dashboard: the call "rings" there, and answering
    connects the browser (Twilio Voice SDK) to our TwiML App webhook."""

    RING_S = 120.0

    def __init__(self, st: State) -> None:
        self.st = st

    async def dial(self, search: LiveSearch, place: Place, t_case: float) -> None:
        self.st.budget.note_call()
        search.incoming = {
            "place_id": place.place_id,
            "name": place.name,
            **judge_hint(search, place.place_id, t_case),
        }
        search.clock.set_speed(1.0)
        task = asyncio.create_task(self._ring_timeout(search, place.place_id))
        self.st.background.add(task)
        task.add_done_callback(self.st.background.discard)

    async def _ring_timeout(self, search: LiveSearch, place_id: int) -> None:
        await asyncio.sleep(self.RING_S)
        if search.incoming and search.incoming.get("place_id") == place_id:
            search.incoming = None
            no_answer = CallOutcome(place_id, search.clock.now(), answered=False)
            await search.submit(search.on_outcome, no_answer)
            search.clock.set_speed(search.demo_speed)


def judge_hint(search: LiveSearch, place_id: int, t_case: float) -> dict[str, Any]:
    """What the judge, playing the clerk, would know: whether (in the simulation) the
    person walked past their shop, how long ago and which way."""
    j = search.judge
    if j is None or j["place_id"] != place_id:
        return {}
    if j["pass_t"] is None or j["pass_t"] > t_case:
        return {"passed": False}
    return {
        "passed": True,
        "minutes_ago": max(1, round((t_case - j["pass_t"]) / 60)),
        "heading": j["heading"],
    }


# ---------------------------------------------------------------------------- twilio auth
async def verify(request: Request) -> dict[str, str]:
    form = {k: str(v) for k, v in (await request.form()).items()}
    st = state()
    if st.settings.validate_twilio:
        url = st.settings.public_url + request.url.path
        if request.url.query:
            url += "?" + request.url.query
        sig = request.headers.get("x-twilio-signature", "")
        if not RequestValidator(st.settings.twilio_token).validate(url, form, sig):
            raise HTTPException(403, "bad Twilio signature")
    return form


def twiml(body: str) -> Response:
    return Response(content=body, media_type="application/xml")


# The demo's (fictional) callback number, written out for speech. "zero", not "oh": the
# voice reads a lone "oh" as an exclamation.
CALLBACK_SPOKEN = os.environ.get("SEARCHLIGHT_CALLBACK", "five five five, zero one two three")

E164 = re.compile(r"\+[1-9]\d{7,14}")

INBOUND_MESSAGE = (
    "Hello, this is the Searchlight demonstration line. Searchlight calls shops to help "
    "find a missing person. To try it, open the Searchlight website, enter your phone "
    "number, and press Start. Your phone will ring as one of the shops. Goodbye."
)


@app.post("/twilio/inbound")
async def inbound(request: Request) -> Response:
    """Someone dialled the demo number, often a judge calling back: say what it is."""
    await verify(request)
    return twiml(relay.voicemail_twiml(INBOUND_MESSAGE))


# ---------------------------------------------------------------------------- webhooks
@app.post("/twilio/answer/{search_id}/{place_id}")
async def answer(search_id: str, place_id: int, request: Request) -> Response:
    await verify(request)
    st = state()
    base = st.settings.public_url
    ws = base.replace("https://", "wss://", 1) + "/twilio/relay"
    return twiml(
        relay.connect_twiml(
            ws,
            f"{base}/twilio/action/{search_id}/{place_id}",
            {"search_id": search_id, "place_id": str(place_id)},
            hints=_hints(search_id),
        )
    )


@app.post("/twilio/amd/{search_id}/{place_id}")
async def amd(search_id: str, place_id: int, request: Request) -> PlainTextResponse:
    form = await verify(request)
    answered_by = form.get("AnsweredBy", "")
    call = state().calls.get(form.get("CallSid", ""))
    if call and answered_by.startswith("machine") and call.ws is not None:
        with suppress(RuntimeError):
            await call.ws.send_text(relay.end_session("voicemail"))
    return PlainTextResponse("ok")


@app.post("/twilio/action/{search_id}/{place_id}")
async def action(search_id: str, place_id: int, request: Request) -> Response:
    form = await verify(request)
    reason = ""
    with suppress(ValueError, TypeError):
        reason = json.loads(form.get("HandoffData", "{}")).get("reason", "")
    if reason == "voicemail":
        b = state().briefs.get(search_id, {})
        msg = (
            f"Hello, this is an automated call for {state().settings.agency}. "
            f"{b.get('person_name', 'A vulnerable person')} is missing near you: "
            f"{b.get('description', '')}. If you see them, please call "
            f"{b.get('callback_number', 'the police non-emergency line')}. Thank you."
        )
        return twiml(relay.voicemail_twiml(msg))
    return twiml(relay.hangup_twiml())


@app.post("/twilio/status/{search_id}/{place_id}")
async def status(search_id: str, place_id: int, request: Request) -> PlainTextResponse:
    form = await verify(request)
    st = state()
    search = st.searches.get(search_id)
    call_status = form.get("CallStatus", "")
    if search and call_status in ("no-answer", "busy", "failed", "canceled"):
        no_answer = CallOutcome(place_id, search.clock.now(), answered=False)
        await search.submit(search.on_outcome, no_answer)
        search.clock.set_speed(search.demo_speed)
    return PlainTextResponse("ok")


# ---------------------------------------------------------------------------- trial mode
TRIAL_TURN_TIMEOUT_S = 4.0  # Twilio trial: TwiML fetch timeout is 5 s


# Trial-mode speech recognition (<Gather>). Deepgram Nova-3 is the most accurate model
# Gather offers for English; other languages use Google's V2 telephony model. A named
# model needs a numeric speechTimeout: the seconds of silence that end an answer. "auto"
# cut people off at the first pause ("Yes... [pause] about seven minutes ago").
GATHER_END_SILENCE_S = 2
GATHER_START_WAIT_S = 8  # how long to wait for the person to start speaking


def _speech_model(lang: str) -> str:
    return "deepgram_nova-3" if lang.lower().startswith("en") else "googlev2_telephony"


def _hints(sid: str) -> str:
    """Words this call is likely to contain, to steer recognition."""
    b = state().briefs.get(sid, {})
    words = [
        "seen him", "saw him", "seen her", "saw her", "minutes ago", "heading", "north",
        "south", "east", "west", "cane", "walker", "jacket", "hat", "still here",
    ]  # fmt: skip
    if b.get("person_name"):
        words.append(str(b["person_name"]))
    return ", ".join(words)


def _gather(sid: str, pid: int, lang: str, say: str = "") -> str:
    """Listen for the person's answer. What we say goes inside the <Gather>, so
    listening starts the moment our voice stops."""
    base = state().settings.public_url
    inner = f'<Say language="{lang}">{relay._esc(say)}</Say>' if say else ""
    return (
        f'<Gather input="speech" action="{base}/twilio/trial/turn/{sid}/{pid}" method="POST" '
        f'language="{lang}" speechModel="{_speech_model(lang)}" '
        f'speechTimeout="{GATHER_END_SILENCE_S}" timeout="{GATHER_START_WAIT_S}" '
        f'hints={quoteattr(_hints(sid))} actionOnEmptyResult="true">{inner}</Gather>'
    )


SAY_AGAIN = {
    "en": "Sorry, I didn't catch that. Could you say it again?",
    "es": "Perdone, no le he oído. ¿Puede repetirlo?",
}


def _trial_agent(
    st: State, call_sid: str, sid: str, pid: int
) -> tuple[ActiveCall, list[dict[str, Any]]]:
    """One agent per call; ``outbox`` collects what it would have streamed to
    ConversationRelay (text tokens, key presses, language switches, end)."""
    call = st.calls.setdefault(call_sid, ActiveCall(sid, pid))
    if call.agent is None:
        outbox: list[dict[str, Any]] = []

        async def send(m: str) -> None:
            outbox.append(json.loads(m))

        call.agent = _make_agent(st, sid, pid, send, hold_before_end=False)
        call.outbox = outbox
    return call, call.outbox


@app.post("/twilio/trial/answer/{search_id}/{place_id}")
async def trial_answer(search_id: str, place_id: int, request: Request) -> Response:
    form = await verify(request)
    st = state()
    _trial_agent(st, form.get("CallSid", ""), search_id, place_id)
    search = st.searches.get(search_id)
    if search and place_id in search.calls:
        search.calls[place_id].status = CallStatus.TALKING
    # Listen first: the agent speaks once a person says hello (never into voicemail).
    gather = _gather(search_id, place_id, "en-US")
    return twiml(f'<?xml version="1.0" encoding="UTF-8"?><Response>{gather}</Response>')


@app.post("/twilio/trial/turn/{search_id}/{place_id}")
async def trial_turn(search_id: str, place_id: int, request: Request) -> Response:
    form = await verify(request)
    st = state()
    call, outbox = _trial_agent(st, form.get("CallSid", ""), search_id, place_id)
    agent = call.agent
    assert agent is not None
    if time.monotonic() - call.started > st.limits.max_call_s:
        await agent.close()
        return twiml(
            '<?xml version="1.0" encoding="UTF-8"?><Response>'
            f'<Say language="{call.lang}">Thank you for your help. We have to end the call now. '
            "Goodbye.</Say><Hangup/></Response>"
        )
    heard = form.get("SpeechResult", "").strip()
    call.silences = 0 if heard else call.silences + 1
    if not heard and agent.opened and call.silences == 1:
        # Mid-conversation silence is usually a missed answer: ask again once, without
        # a model call. A second silence goes to the agent, which ends politely.
        again = SAY_AGAIN["es" if call.lang.startswith("es") else "en"]
        agent.transcript.append(("us", again))
        return twiml(
            '<?xml version="1.0" encoding="UTF-8"?><Response>'
            f"{_gather(search_id, place_id, call.lang, again)}</Response>"
        )
    heard = heard or SILENCE
    outbox.clear()
    await agent.on_prompt(heard)
    try:
        await asyncio.wait_for(agent.wait(), TRIAL_TURN_TIMEOUT_S)
    except TimeoutError:
        await agent.close()
        return twiml(
            '<?xml version="1.0" encoding="UTF-8"?><Response>'
            f"{_gather(search_id, place_id, call.lang, 'Sorry, one moment.')}</Response>"
        )
    said = "".join(m["token"] for m in outbox if m["type"] == "text").strip()
    digits = "".join(m["digits"] for m in outbox if m["type"] == "sendDigits")
    for m in outbox:
        if m["type"] == "language":
            call.lang = m.get("ttsLanguage", call.lang)
    ended = any(m["type"] == "end" for m in outbox)
    parts = []
    if digits:
        parts.append(f'<Play digits="{digits}"/>')
    if ended:
        if said:
            parts.append(f'<Say language="{call.lang}">{relay._esc(said)}</Say>')
        parts.append("<Hangup/>")
    else:
        parts.append(_gather(search_id, place_id, call.lang, said))
    return twiml(
        '<?xml version="1.0" encoding="UTF-8"?><Response>' + "".join(parts) + "</Response>"
    )


@app.post("/twilio/trial/status/{search_id}/{place_id}")
async def trial_status(search_id: str, place_id: int, request: Request) -> PlainTextResponse:
    form = await verify(request)
    st = state()
    call = st.calls.get(form.get("CallSid", ""))
    if call is not None and call.agent is not None and form.get("CallStatus") == "completed":
        task = asyncio.create_task(finish_call(st, call))
        st.background.add(task)
        task.add_done_callback(st.background.discard)
    elif form.get("CallStatus") in ("no-answer", "busy", "failed", "canceled"):
        search = st.searches.get(search_id)
        if search is not None:
            await search.submit(
                search.on_outcome, CallOutcome(place_id, search.clock.now(), answered=False)
            )
            search.clock.set_speed(search.demo_speed)
    return PlainTextResponse("ok")


# ---------------------------------------------------------------------------- browser calls
@app.get("/api/voice/token")
async def voice_token(search: str, request: Request) -> dict[str, str]:
    """Short-lived token letting this browser answer the call that is ringing for
    ``search``. Only issued while that call rings, so tokens cannot be farmed."""
    st = state()
    s_ = st.settings
    if not s_.browser_calls_enabled:
        raise HTTPException(503, "browser calls are not configured")
    live = st.searches.get(search)
    if live is None or live.incoming is None:
        raise HTTPException(409, "no call is ringing for this search")
    if not st.token_rate.allow(st.visitor(request)):
        raise HTTPException(429, "too many calls from this browser; try again later")
    identity = f"judge-{uuid.uuid4().hex[:8]}"
    token = AccessToken(
        s_.twilio_sid, s_.twilio_api_key, s_.twilio_api_secret, identity=identity, ttl=900
    )
    token.add_grant(VoiceGrant(outgoing_application_sid=s_.twiml_app_sid, incoming_allow=False))
    return {"token": token.to_jwt(), "identity": identity}


@app.post("/twilio/client")
async def client_call(request: Request) -> Response:
    """TwiML App voice webhook: the judge answered the ringing shop call in the browser."""
    form = await verify(request)
    st = state()
    sid, pid = form.get("search_id", ""), int(form.get("place_id", "-1") or -1)
    search = st.searches.get(sid)
    if search is None or pid not in search.case.places:
        return twiml(relay.hangup_twiml())
    search.incoming = None
    if pid in search.calls:
        search.calls[pid].status = CallStatus.TALKING
    call_sid = form.get("CallSid", "")
    st.calls[call_sid] = ActiveCall(sid, pid)
    if st.settings.twilio_trial:
        _trial_agent(st, call_sid, sid, pid)
        gather = _gather(sid, pid, "en-US")
        return twiml(f'<?xml version="1.0" encoding="UTF-8"?><Response>{gather}</Response>')
    base = st.settings.public_url
    ws = base.replace("https://", "wss://", 1) + "/twilio/relay"
    return twiml(
        relay.connect_twiml(
            ws,
            f"{base}/twilio/action/{sid}/{pid}",
            {"search_id": sid, "place_id": str(pid)},
            hints=_hints(sid),
        )
    )


@app.post("/twilio/client-status")
async def client_status(request: Request) -> PlainTextResponse:
    """TwiML App status callback: a browser call ended (trial mode extracts here; full
    mode extracts when the ConversationRelay socket closes)."""
    form = await verify(request)
    st = state()
    call = st.calls.get(form.get("CallSid", ""))
    if (
        call is not None
        and call.agent is not None
        and call.ws is None
        and form.get("CallStatus") == "completed"
    ):
        task = asyncio.create_task(finish_call(st, call))
        st.background.add(task)
        task.add_done_callback(st.background.discard)
    return PlainTextResponse("ok")


# ---------------------------------------------------------------------------- relay socket
@app.websocket("/twilio/relay")
async def relay_socket(ws: WebSocket) -> None:
    st = state()
    if st.settings.validate_twilio:
        url = st.settings.public_url.replace("https://", "wss://", 1) + "/twilio/relay"
        sig = ws.headers.get("x-twilio-signature", "")
        v = RequestValidator(st.settings.twilio_token)
        if not (v.validate(url, {}, sig) or v.validate(url + "/", {}, sig)):
            await ws.close(code=1008)
            return
    await ws.accept()
    call: ActiveCall | None = None
    try:
        while True:
            msg = relay.parse_inbound(await ws.receive_text())
            if isinstance(msg, relay.Setup):
                call = st.calls.setdefault(
                    msg.call_sid,
                    ActiveCall(
                        msg.custom_parameters.get("search_id", ""),
                        int(msg.custom_parameters.get("place_id", "-1")),
                    ),
                )
                call.ws = ws
                call.agent = make_agent(st, call, ws)
                search = st.searches.get(call.search_id)
                if search and call.place_id in search.calls:
                    search.calls[call.place_id].status = CallStatus.TALKING
            elif call is None or call.agent is None:
                continue
            elif isinstance(msg, relay.Prompt):
                stop_watch(call)
                call.silences = 0
                if time.monotonic() - call.started > st.limits.max_call_s:
                    await ws.send_text(
                        relay.text_token("Thank you for your help. Goodbye.", last=True)
                    )
                    await ws.send_text(relay.end_session("time_limit"))
                    continue
                call.heard_at = time.monotonic()
                await call.agent.on_prompt(msg.voice_prompt)
            elif isinstance(msg, relay.Interrupt):
                watch_silence(call, LISTEN_FOR_S)  # they are talking; their words should follow
                await call.agent.on_interrupt(msg.utterance_until_interrupt)
            elif isinstance(msg, relay.Dtmf):
                await call.agent.on_dtmf(msg.digit)
            elif isinstance(msg, relay.RelayError):
                log.warning("relay error: %s", msg.description)
    except WebSocketDisconnect:
        pass
    finally:
        if call is not None:
            stop_watch(call)
        if call is not None and call.reply_ms:
            r = sorted(call.reply_ms)
            log.info(
                "reply latency ms: median %d, max %d over %d turns", r[len(r) // 2], r[-1], len(r)
            )
        if call is not None and call.agent is not None:
            await call.agent.close()
            task = asyncio.create_task(finish_call(st, call))
            st.background.add(task)
            task.add_done_callback(st.background.discard)


# ConversationRelay sends nothing while the line is quiet, so an answer its speech
# recognition misses would leave the call silent (seen on a real call, 17 Dec 2026).
# Once our line has had time to play, wait this long for an answer, then ask once more;
# after a second silence the agent ends the call politely, as on turn-by-turn calls.
LISTEN_FOR_S = 8.0
SPOKEN_WORDS_PER_S = 2.5
_watch_tasks: set[asyncio.Task[None]] = set()


def watch_silence(call: ActiveCall, after_s: float) -> None:
    """(Re)start the silence watch; the person's next words stop it."""
    stop_watch(call)
    call.watch = asyncio.create_task(_silence_watch(call, after_s))


def stop_watch(call: ActiveCall) -> None:
    if call.watch is not None and call.watch is not asyncio.current_task():
        call.watch.cancel()
    call.watch = None


async def _silence_watch(call: ActiveCall, after_s: float) -> None:
    await asyncio.sleep(after_s)
    agent, ws = call.agent, call.ws
    if agent is None or ws is None or agent.ended:
        return
    call.silences += 1
    if call.silences >= 2:  # the agent says goodbye and ends the call
        call.watch = None
        task = asyncio.create_task(agent.on_prompt(SILENCE))
        _watch_tasks.add(task)
        task.add_done_callback(_watch_tasks.discard)
        return
    again = SAY_AGAIN[agent.language]
    agent.transcript.append(("us", again))
    await ws.send_text(relay.text_token(again, last=True))
    call.watch = asyncio.create_task(
        _silence_watch(call, len(again.split()) / SPOKEN_WORDS_PER_S + LISTEN_FOR_S)
    )


def make_agent(st: State, call: ActiveCall, ws: WebSocket) -> CallAgent:
    async def send(m: str) -> None:
        await ws.send_text(m)
        out = json.loads(m)
        if out.get("type") == "text":
            watch_silence(
                call, len(out.get("token", "").split()) / SPOKEN_WORDS_PER_S + LISTEN_FOR_S
            )
        elif out.get("type") == "end":
            stop_watch(call)
        # Our share of the turn: the person's words arrive -> our reply leaves. Twilio's
        # end-of-turn detection before it and speech synthesis after it are not included.
        if call.heard_at is not None and json.loads(m).get("type") == "text":
            ms = round((time.monotonic() - call.heard_at) * 1000)
            call.reply_ms.append(ms)
            call.heard_at = None
            log.info("reply latency ms: %d", ms)

    return _make_agent(st, call.search_id, call.place_id, send)


def _make_agent(
    st: State,
    search_id: str,
    place_id: int,
    send: Callable[[str], Awaitable[None]],
    *,
    hold_before_end: bool = True,
) -> CallAgent:
    if st.llm is None:
        raise RuntimeError("Gemini not configured: set SEARCHLIGHT_VERTEX_PROJECT and model")
    search = st.searches[search_id]
    place = search.case.places[place_id]
    b = st.briefs[search_id]
    brief = CallBrief(
        agency=st.settings.agency,
        case_id=spoken_case_number(search_id),
        callback_number=b["callback_number"],
        person_name=b["person_name"],
        description=b["description"],
        last_seen=b["last_seen"],
        minutes_missing=int(search.clock.now() / 60),
        place_name=place.name,
        place_kind=place.category.replace("_", " "),
        camera_since=b["camera_since"],
        sex=b.get("sex"),
        kind=b.get("kind", "dementia"),
        condition=b.get("condition", DEMENTIA_CONDITION),
    )
    agent = CallAgent(st.llm, brief, send, hold_before_end=hold_before_end)
    search.live_call = {
        "place_id": place_id,
        "name": place.name,
        "transcript": agent.transcript,  # the agent appends as the call goes
        "ended": False,
        "summary": None,
        "saw": None,
    }
    return agent


def spoken_case_number(search_id: str) -> str:
    """A case number a clerk can hear and write down: four digits, read one by one. The
    search id is hex, which the voice would read out as letters and numbers."""
    n = int(hashlib.sha256(search_id.encode()).hexdigest()[:8], 16) % 9000 + 1000
    return " ".join(str(n))


def call_stats(call: ActiveCall) -> dict[str, Any]:
    """What the judge's own call shows about the voice agent: how often it replied,
    how fast (our share: their words arrive -> our reply leaves; see make_agent) and
    how often they cut in."""
    r = sorted(call.reply_ms)
    said = call.agent.transcript if call.agent else []
    return {
        "replies": len(r),
        "reply_s": round(r[len(r) // 2] / 1000, 1) if r else None,
        "interrupts": sum(1 for who, _ in said if who == "us (cut off)"),
    }


async def finish_call(st: State, call: ActiveCall) -> None:
    search = st.searches.get(call.search_id)
    if search is None or call.agent is None or st.llm is None:
        return
    live = search.live_call if (search.live_call or {}).get("place_id") == call.place_id else None
    if live is not None:
        live["ended"] = True
    report = await extract_report(st.llm, call.agent.brief, call.agent.transcript)
    outcome = report_to_outcome(report, call.place_id, search.clock.now())
    await search.submit(search.on_outcome, outcome, report.summary)
    if live is not None:
        live.update(summary=report.summary, saw=outcome.saw, stats=call_stats(call))
    search.clock.set_speed(search.demo_speed)
    st.budget.note_tokens(call.agent.usage["input"] + call.agent.usage["output"])
    log.warning(
        "call to place %s: %s | Gemini tokens for the conversation: %d in, %d out",
        call.place_id,
        report.summary,
        call.agent.usage["input"],
        call.agent.usage["output"],
    )


# ---------------------------------------------------------------------------- demo API
DEMO_SEED = 63  # judge's shop passed 7 min before the call (scripts/demo_replay.py): found in
# 30-32 min if the judge answers (never off her trail), 43 min if they decline
Story = Literal["dementia", "autism_child"]


class DemoRequest(BaseModel):
    seed: int = DEMO_SEED
    judge_phone: str | None = Field(None, description="E.164 number to receive a real call")
    speed: float = Field(6.0, ge=1.0, le=120.0, description="case seconds per wall second")
    browser: bool = Field(False, description="judge answers the AI in the browser")
    story: Story = Field("dementia", description="who is missing: dementia or autism_child")


def demo_incident(
    st: State, seed: int, story: str
) -> tuple[
    Trajectory,
    dict[str, str],
    tuple[float, float],
    tuple[tuple[float, float], ...],
    IncidentConfig,
    dict[str, Any],
]:
    """Demo incident ``seed`` of a story: the truth, the person, and the call brief."""
    cfg = IncidentConfig.for_subject(story)
    truth, subject, ipp, familiar = make_incident(st.graph, seed, cfg, st.attractors)
    minutes = round(cfg.report_delay_s / 60)
    brief = brief_fields(subject, story, nearest_place_name(st, ipp), minutes)
    return truth, subject, ipp, familiar, cfg, brief


@app.post("/api/demo")
async def start_demo(req: DemoRequest, request: Request) -> dict[str, Any]:
    st = state()
    st.admit(request, req.judge_phone)
    truth, subject, ipp, familiar, cfg, brief = demo_incident(st, req.seed, req.story)
    return launch_search(
        st,
        truth,
        subject,
        ipp,
        familiar,
        cfg.report_delay_s,
        req.speed,
        req.judge_phone,
        req.seed,
        brief,
        browser=req.browser,
        model=SUBJECTS[req.story],
    )


def launch_search(
    st: State,
    truth: Trajectory,
    subject: dict[str, str],
    ipp: tuple[float, float],
    familiar: tuple[tuple[float, float], ...],
    reported_at_s: float,
    speed: float,
    judge_phone: str | None,
    seed: int,
    brief: dict[str, Any],
    person: dict[str, Any] | None = None,
    browser: bool = False,
    model: SubjectModel = DEMENTIA,
) -> dict[str, Any]:
    """Start a (demo) search: simulated town and witnesses, plus a real call to the
    judge's phone when one is given and live calls are configured."""
    cfg = IncidentConfig()
    world = World(
        st.places,
        truth,
        subject,
        np.random.default_rng(seed * 7919 + 1),
        per_call_seed=seed,
        model=model,
    )
    drawn_to = st.attractors.get(model.attractor or "", ())
    case = SearchCase(
        st.graph,
        st.places,
        CaseSetup(
            ipp,
            model.describe(subject, cfg.clutter_match),
            familiar,
            reported_at_s=reported_at_s,
            attractors=drawn_to,
        ),
        seed=seed,
        filter_config=FilterConfig(n_particles=4000, false_alarm_prior=cfg.false_alarm_prior),
        motion=model.motion,
    )
    sid = uuid.uuid4().hex[:8]
    # The judge's shop rings in the second wave (~1.5 min in, after the first wave at
    # +30 s), so the judge first sees the search start, then gets the call.
    pin_at = reported_at_s + 60.0
    t_ring = reported_at_s + 90.0
    judge_place, judge_pass_t = (
        pick_judge_place(st.places, truth, reported_at_s, t_ring)
        if (judge_phone or browser)
        else (None, None)
    )
    sim = SimDialer(world)

    decided: list[Dialer] = []

    def judge_dialer() -> Dialer:
        # Decided once, when first needed: if today's call budget is spent, the judge's
        # shop is simulated like the others instead of ringing.
        if not decided:
            d: Dialer = sim
            if st.budget.can_call():
                if browser and st.settings.browser_calls_enabled:
                    d = BrowserDialer(st)
                elif judge_phone and st.settings.calls_enabled and st.settings.allow_phone_calls:
                    d = (
                        TrialDialer(st, judge_phone)
                        if st.settings.twilio_trial
                        else TwilioDialer(st, judge_phone)
                    )
            decided.append(d)
        return decided[0]

    def dialer_for(p: Place) -> Dialer:
        if judge_place is not None and p.place_id == judge_place:
            return judge_dialer()
        return sim

    officers = [
        Unit(np.asarray(ipp, dtype=np.float64), np.asarray(ipp, dtype=np.float64))
        for _ in range(cfg.n_officers)
    ]
    search = LiveSearch(
        sid,
        case,
        Clock(reported_at_s, speed=speed),
        st.to_lonlat,
        dialer_for,
        demo_speed=speed,
        rng_seed=seed,
        idle_stop_s=st.limits.idle_stop_s,
        truth_xy=truth.at,
        officers=officers,
        officers_at=reported_at_s + cfg.officer_delay_s,
        ipp=ipp,
        person=(person or {"name": brief["person_name"], "description": brief["description"]})
        | {"kind": model.kind, "water": water_points(st, drawn_to)},
    )
    if judge_place is not None:
        search.pinned = [judge_place]
        search.pin_at = pin_at
        search.judge = {
            "place_id": judge_place,
            "pass_t": judge_pass_t,
            "heading": (
                compass(truth.heading_at(judge_pass_t)) if judge_pass_t is not None else None
            ),
        }
    st.searches[sid] = search
    st.briefs[sid] = brief
    st.tasks[sid] = asyncio.create_task(search.run())
    return {
        "search_id": sid,
        "judge_place": judge_place,
        "judge_place_name": st.places[judge_place].name if judge_place is not None else None,
        "live_calls": st.settings.calls_enabled,
        "browser_call": bool(browser and st.settings.browser_calls_enabled),
    }


# ---------------------------------------------------------------------------- families
@app.post("/api/profiles")
async def create_profile(request: Request) -> dict[str, str]:
    st = state()
    if profiles.count() >= st.limits.max_profiles:
        raise HTTPException(503, "The demo has stored as many profiles as it can.")
    if not st.profile_rate.allow(st.visitor(request)):
        raise HTTPException(429, "You've saved several profiles recently. Please try again later.")
    form = await request.form()
    raw = form.get("profile")
    if not isinstance(raw, str):
        raise HTTPException(400, "missing profile")
    try:
        profile = Profile.model_validate_json(raw)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    photo = form.get("photo")
    data = await photo.read() if isinstance(photo, UploadFile) else None
    if data and len(data) > 5_000_000:
        raise HTTPException(413, "photo too large (max 5 MB)")
    for p in profile.places:
        if not in_town(state(), p.lat, p.lon):
            raise HTTPException(422, f"{p.label} is outside the demo area")
    return {"profile_id": profiles.save(profile, data)}


@app.get("/api/profiles/{pid}")
async def get_profile(pid: str) -> dict[str, Any]:
    try:
        p = profiles.load(pid)
    except KeyError as e:
        raise HTTPException(404) from e
    return {**p.model_dump(), "has_photo": profiles.photo_path(pid) is not None}


@app.get("/api/profiles/{pid}/photo")
async def get_photo(pid: str) -> FileResponse:
    try:
        path = profiles.photo_path(pid)
    except KeyError as e:
        raise HTTPException(404) from e
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


class StartRequest(BaseModel):
    last_seen_lat: float
    last_seen_lon: float
    minutes_ago: float = Field(5.0, ge=0, le=120)
    wearing: Wearing = Field(default_factory=Wearing)
    judge_phone: str | None = None
    browser: bool = False
    speed: float = Field(6.0, ge=1.0, le=120.0)


@app.post("/api/profiles/{pid}/start")
async def start_from_profile(pid: str, req: StartRequest, request: Request) -> dict[str, Any]:
    """The family's one-tap start. In this demo the town's shops are simulated (we do
    not phone real businesses about a fictional person); a judge's own phone can ring
    as one of them. A real deployment would also notify the local police."""
    st = state()
    st.admit(request, req.judge_phone)
    try:
        profile = profiles.load(pid)
    except KeyError as e:
        raise HTTPException(404) from e
    if not in_town(st, req.last_seen_lat, req.last_seen_lon):
        raise HTTPException(422, "last-seen point is outside the demo area")
    ipp = to_xy(st, req.last_seen_lat, req.last_seen_lon)
    familiar = tuple(to_xy(st, p.lat, p.lon) for p in profile.places)
    subject = profiles.engine_attrs(profile, req.wearing)
    seed = int(uuid.uuid4().int % 2**31)
    rng = np.random.default_rng(seed)
    truth = simulate_profile_truth(st, ipp, familiar, rng)
    reported = max(req.minutes_ago, 1.0) * 60.0
    desc = profiles.spoken_description(profile, req.wearing)
    brief = {
        "person_name": profile.name,
        "description": desc,
        "last_seen": f"about {int(req.minutes_ago)} minutes ago",
        "callback_number": CALLBACK_SPOKEN,
        "camera_since": {"male": "when he", "female": "when she"}.get(
            profile.sex or "", "when they"
        )
        + " went missing",
        "sex": profile.sex,
        "kind": "dementia",
        "condition": DEMENTIA_CONDITION,
    }
    person = {
        "name": profile.name,
        "description": desc,
        "photo": f"/api/profiles/{pid}/photo" if profiles.photo_path(pid) else None,
    }
    return launch_search(
        st,
        truth,
        subject,
        ipp,
        familiar,
        reported,
        req.speed,
        req.judge_phone,
        seed,
        brief,
        person,
        browser=req.browser,
    )


def simulate_profile_truth(
    st: State,
    ipp: tuple[float, float],
    familiar: tuple[tuple[float, float], ...],
    rng: np.random.Generator,
) -> Trajectory:
    """Demo ground truth: half the time the person heads for one of the places the
    family named (the Herbert-Protocol case); otherwise the calibrated walker."""
    params = TruthParams.sample(st.graph, st.graph.nearest_node(ipp), rng)
    if familiar and rng.random() < 0.5:
        goal = st.graph.nearest_node(familiar[int(rng.integers(len(familiar)))])
        params = dataclasses.replace(params, mode="goal", goal_node=goal)
    return simulate_truth(st.graph, ipp, 4 * 3600.0, rng, params)


def to_xy(st: State, lat: float, lon: float) -> tuple[float, float]:
    x, y = st.from_lonlat.transform(lon, lat)
    return float(x), float(y)


def in_town(st: State, lat: float, lon: float) -> bool:
    x, y = to_xy(st, lat, lon)
    x0, y0, x1, y1 = st.graph.bounds()
    return x0 <= x <= x1 and y0 <= y <= y1


@app.get("/family")
async def family_page() -> FileResponse:
    return FileResponse(STATIC / "family.html")


def pick_judge_place(
    places: list[Place], truth: Trajectory, t_report: float, t_ring: float | None = None
) -> tuple[int, float | None]:
    """The judge's shop, and when (case time) the person passed it. Preferably a shop he
    passed 2 to 15 minutes before the judge's phone rings at ``t_ring`` (closest to 7
    minutes): a clerk who noticed him then has something true and useful to say.
    Otherwise a shop he passes soon after the search starts (widening the window), and
    if he passes none at all, the one nearest him ten minutes in (pass time None)."""
    if t_ring is not None:
        best, best_t, best_gap = -1, 0.0, float("inf")
        for p in places:
            tc = truth.closest_time(p.xy, p.radius_m, t_ring - 900, t_ring - 120)
            if tc is not None and abs(t_ring - 420 - tc) < best_gap:
                best, best_t, best_gap = p.place_id, tc, abs(t_ring - 420 - tc)
        if best >= 0:
            return best, best_t
    for a, b in ((t_report - 600, t_report + 1800), (t_report - 1800, t_report + 3600)):
        best, best_t = -1, float("inf")
        for p in places:
            tc = truth.closest_time(p.xy, p.radius_m, a, b)
            if tc is not None and tc < best_t:
                best, best_t = p.place_id, tc
        if best >= 0:
            return best, best_t
    here = truth.at(t_report + 600)
    near = min(places, key=lambda p: float(np.hypot(p.xy[0] - here[0], p.xy[1] - here[1])))
    return near.place_id, None


def compass(heading_rad: float) -> str:
    """Math-convention heading (east = 0, counter-clockwise) to the four directions the
    call report understands."""
    return ("east", "north", "west", "south")[round(heading_rad / (np.pi / 2)) % 4]


_SPOKEN = {5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty-five", 30: "thirty"}


def brief_fields(
    subject: dict[str, str], kind: str = "dementia", near: str = "", minutes: int = 20
) -> dict[str, Any]:
    """What the call says about the person (fictional names; the town is simulated)."""
    male = subject.get("sex") == "male"
    poss = "his" if male else "her"
    colour = subject.get("top_color")
    plain = colour and colour != "other"
    where = f"near {near} " if near else ""
    fields: dict[str, Any] = {
        "last_seen": f"{where}about {_SPOKEN.get(minutes, str(minutes))} minutes ago",
        "callback_number": CALLBACK_SPOKEN,
        "sex": subject.get("sex"),
        "kind": kind,
    }
    if kind == "autism_child":
        top = f"a {colour} hoodie" if plain else "a hoodie"
        return fields | {
            "person_name": "Leo" if male else "Maya",
            "description": f"a {'boy' if male else 'girl'} of about eight, wearing {top}",
            "camera_since": "a quarter to three",
            "condition": f"is autistic, may not answer to {poss} name, and may be drawn to water",
        }
    age = f"in {poss} eighties" if subject.get("age_band") == "75_plus" else f"in {poss} sixties"
    jacket = f"a {colour} jacket" if plain else "a jacket"
    aid = ", walks with a cane" if subject.get("walking_aid") == "cane" else ""
    return fields | {
        "person_name": "Harold" if male else "Margaret",
        "description": f"an older {'man' if male else 'woman'} {age}, wearing {jacket}{aid}",
        "camera_since": "three o'clock",
        "condition": "may be confused and may not ask for help",
    }


def nearest_place_name(st: State, xy: tuple[float, float]) -> str:
    """A landmark for "last seen near ...": the closest place (fictional name, real
    location), since the street graph carries no street names."""
    d = [(p.xy[0] - xy[0]) ** 2 + (p.xy[1] - xy[1]) ** 2 for p in st.places]
    return st.places[int(np.argmin(d))].name


def water_points(st: State, features: tuple[tuple[int, ...], ...]) -> list[list[float]]:
    """Street points that reach water the person may head for (empty for dementia)."""
    if not features:
        return []
    nodes = sorted({n for f in features for n in f})
    lon, lat = st.to_lonlat.transform(st.graph.node_xy[nodes, 0], st.graph.node_xy[nodes, 1])
    return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(lat, lon, strict=True)]


class DeclineRequest(BaseModel):
    place_id: int


@app.post("/api/searches/{search_id}/decline")
async def decline_call(search_id: str, req: DeclineRequest) -> dict[str, bool]:
    """The judge declined the ringing shop call: it counts as not answered."""
    search = state().searches.get(search_id)
    if search is None:
        raise HTTPException(404, "no such search")
    if not search.incoming or search.incoming.get("place_id") != req.place_id:
        return {"declined": False}
    search.incoming = None
    no_answer = CallOutcome(req.place_id, search.clock.now(), answered=False)
    await search.submit(search.on_outcome, no_answer)
    search.clock.set_speed(search.demo_speed)
    return {"declined": True}


@app.get("/api/demo/story")
async def demo_story(seed: int = DEMO_SEED, story: Story = "dementia") -> dict[str, Any]:
    """Who is missing in demo incident ``seed`` of a story, for the start screen."""
    st = state()
    _, subject, ipp, _, cfg, b = demo_incident(st, seed, story)
    lon, lat = st.to_lonlat.transform(*ipp)
    male = subject.get("sex") == "male"
    he, poss = ("He", "his") if male else ("She", "her")
    child = story == "autism_child"
    m = SUBJECTS[story]
    return {
        "story": story,
        "name": b["person_name"],
        "description": b["description"],
        "minutes_missing": round(cfg.report_delay_s / 60),
        "headline": (
            f"{b['person_name']} slipped away from {poss} family"
            if child
            else f"{b['person_name']} walked out of {poss} home"
        )
        + f" {round(cfg.report_delay_s / 60)} minutes ago.",
        "condition": (
            f"{he} is autistic and may not answer to {poss} name."
            if child
            else f"{he} has dementia."
        ),
        "last_seen": b["last_seen"],
        "last_seen_at": [round(lat, 6), round(lon, 6)],
        "water": water_points(st, st.attractors.get(m.attractor or "", ())),
    }


@app.websocket("/api/searches/{search_id}/ws")
async def search_socket(ws: WebSocket, search_id: str) -> None:
    search = state().searches.get(search_id)
    await ws.accept()
    if search is None:
        await ws.close(code=1008)
        return
    q = search.subscribe()
    try:
        await ws.send_json(await search.submit(search.frame))
        while True:
            await ws.send_json(await q.get())
    except WebSocketDisconnect:
        pass
    finally:
        search.unsubscribe(q)


@app.get("/api/searches/{search_id}")
async def get_search(search_id: str) -> dict[str, Any]:
    search = state().searches.get(search_id)
    if search is None:
        raise HTTPException(404)
    return await search.submit(search.frame, 0)


@app.get("/health")  # Cloud Run reserves paths ending in "z", so /healthz is local only
@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    st = state()
    return {
        "ok": True,
        "places": len(st.places),
        "live_calls": st.settings.calls_enabled,
        "browser_calls": st.settings.browser_calls_enabled,
        "trial": st.settings.twilio_trial,
        "llm": st.llm is not None,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
