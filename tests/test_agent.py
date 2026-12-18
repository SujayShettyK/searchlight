from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from google.genai import types

from searchlight.live.agent import (
    SILENCE,
    CallAgent,
    CallBrief,
    CallRead,
    CallReport,
    CaseInSpanish,
)


@dataclass
class Reply:
    """One scripted model response: a parsed object, a block, an error, or a delay."""

    parsed: Any = None
    blocked: bool = False
    error: Exception | None = None
    delay: float = 0.0


@dataclass
class FakeGenAI:
    """Stands in for google.genai.Client: ``client.aio.models.generate_content``.
    Scripted replies are used in order; after them, ``report`` (post-call extraction)."""

    replies: list[Reply] = field(default_factory=list)
    report: CallReport | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def aio(self) -> FakeGenAI:
        return self

    @property
    def models(self) -> FakeGenAI:
        return self

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        r = self.replies.pop(0) if self.replies else Reply(self.report)
        if r.delay:
            await asyncio.sleep(r.delay)
        if r.error:
            raise r.error
        reason = types.FinishReason.SAFETY if r.blocked else types.FinishReason.STOP
        return types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason=reason)],
            parsed=None if r.blocked else r.parsed,
        )


def read(**kw: Any) -> Reply:
    return Reply(CallRead(**kw))


BRIEF = CallBrief(
    "Mission Police District",
    "SL-1042",
    "five five five, oh one two three",
    "Harold",
    "an older man in his eighties, wearing a blue jacket, walks with a cane",
    "near 24th and Mission about twenty minutes ago",
    20,
    "Rosa's Pharmacy",
    "pharmacy",
    "three o'clock",
    sex="male",
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def make_agent(
    client: FakeGenAI, sent: list[dict[str, Any]], brief: CallBrief = BRIEF
) -> CallAgent:
    async def send(m: str) -> None:
        sent.append(json.loads(m))

    return CallAgent(client, brief, send, model="test-model", hold_before_end=False)  # type: ignore[arg-type]


def said(sent: list[dict[str, Any]]) -> list[str]:
    return [m["token"] for m in sent if m["type"] == "text"]


async def turn(agent: CallAgent, text: str) -> None:
    await agent.on_prompt(text)
    await agent.wait()


def test_greeting_gets_scripted_opener_without_a_model_call() -> None:
    sent: list[dict[str, Any]] = []
    client = FakeGenAI()
    agent = make_agent(client, sent)
    run(turn(agent, "Hello, Rosa's Pharmacy."))
    assert client.calls == []
    assert said(sent) == [agent.opener]
    assert agent.opener.startswith("Hello, this is an automated missing-person alert")
    assert sent[0]["last"] is True


def test_never_asks_again_for_what_was_already_said() -> None:
    """The 14 Dec call: time and direction came in one answer, and the old agent asked
    for both again. Now the next question is the only one still open."""
    sent: list[dict[str, Any]] = []
    client = FakeGenAI(
        [
            read(saw="yes", minutes_ago=7, heading="west"),
            read(saw="yes", minutes_ago=7, heading="west", still_in_sight=False),
        ]
    )
    agent = make_agent(client, sent)

    async def go() -> None:
        await turn(agent, "Hello?")
        await turn(agent, "Yes. He walked his head in towards west. Like, seven minutes ago.")
        await turn(agent, "No.")

    run(go())
    lines = said(sent)
    assert lines[1] == "Is he still in sight now?"
    assert lines[2].startswith("Thank you, that really helps") and "Goodbye" in lines[2]
    assert sent[-1]["type"] == "end" and agent.ended == "completed"  # the goodbye hangs up
    # The reader saw the whole call, not just the latest words.
    assert "seven minutes ago" in client.calls[0]["contents"]
    assert "US: Hello, this is an automated" in client.calls[0]["contents"]


def test_asks_each_missing_fact_in_order_then_keeps_him_in_sight() -> None:
    sent: list[dict[str, Any]] = []
    client = FakeGenAI(
        [
            read(saw="yes"),
            read(saw="yes", time_vague=True),
            read(saw="yes", minutes_ago=10),
            read(saw="yes", minutes_ago=10, heading="dont_know"),
            read(saw="yes", minutes_ago=10, heading="dont_know", still_in_sight=True),
        ]
    )
    agent = make_agent(client, sent)

    async def go() -> None:
        for text in ("Hi", "Yes", "A while ago", "Ten minutes", "Didn't notice", "Yes"):
            await turn(agent, text)

    run(go())
    assert said(sent)[1:] == [
        "About how many minutes ago was that?",
        "Roughly five, ten or twenty minutes?",
        "Which way was he heading?",
        "Is he still in sight now?",
        "Please keep him in sight if you safely can, and call five five five, oh one two "
        "three straight away. Thank you so much.",
    ]
    assert agent.ended == "completed"


def test_not_seen_asks_to_look_once_then_ends() -> None:
    sent: list[dict[str, Any]] = []
    client = FakeGenAI([read(saw="no"), read(saw="no")])
    agent = make_agent(client, sent)

    async def go() -> None:
        for text in ("Hello", "No, sorry.", "Nobody out there."):
            await turn(agent, text)

    run(go())
    lines = said(sent)
    assert lines[1].startswith("Could you glance outside now?") and "three o'clock" in lines[1]
    assert lines[2].startswith("Thank you. Please keep an eye out") and agent.ended


def test_their_question_is_answered_then_the_script_goes_on() -> None:
    sent: list[dict[str, Any]] = []
    answer = "This is a real alert, case SL-1042; you can check by calling five five five."
    client = FakeGenAI([read(asked=True, answer=answer)])
    agent = make_agent(client, sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "Is this a scam?")

    run(go())
    assert said(sent)[1] == f"{answer} Have you seen anyone like that in the last half hour?"
    assert agent.ended is None


def test_pronouns_follow_the_missing_person() -> None:
    from dataclasses import replace

    sent: list[dict[str, Any]] = []
    margaret = replace(BRIEF, person_name="Margaret", sex="female")
    client = FakeGenAI([read(saw="yes", minutes_ago=5)])
    agent = make_agent(client, sent, margaret)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "Yes, five minutes ago")

    run(go())
    assert said(sent)[1] == "Which way was she heading?"
    assert "see her" in agent.line("thanks_seen")
    unknown = make_agent(FakeGenAI(), [], replace(BRIEF, sex=None))
    assert unknown.line("in_sight") == "Are they still in sight now?"


def test_child_script_says_autistic_no_chasing_and_water_first() -> None:
    from dataclasses import replace

    leo = replace(
        BRIEF,
        person_name="Leo",
        description="a boy of about eight, wearing a red hoodie",
        kind="autism_child",
        condition="is autistic, may not answer to his name, and may be drawn to water",
    )
    agent = make_agent(FakeGenAI(), [], leo)
    assert "Leo is autistic and may not answer to his name" in agent.opener
    assert agent.opener.endswith("Have you seen a child like that in the last half hour?")
    assert "without chasing or grabbing him" in agent.line("keep_in_sight")
    assert "water" in agent.line("look") and "Leo is autistic" in agent.system
    assert agent.line("in_sight") == "Is he still in sight now?"  # shared lines stay


def test_second_silence_ends_politely_without_a_model_call() -> None:
    sent: list[dict[str, Any]] = []
    client = FakeGenAI()
    agent = make_agent(client, sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, SILENCE)

    run(go())
    assert client.calls == [] and agent.ended == "no_answer" and sent[-1]["type"] == "end"
    assert "please call five five five" in said(sent)[-1]


def test_phone_menu_presses_keys_and_waits() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(speaker="phone_menu", menu_keys="0")]), sent)
    run(turn(agent, "For the pharmacy, press 1. For an operator, press 0."))
    assert sent == [{"type": "sendDigits", "digits": "0"}]
    assert not agent.opened and agent.ended is None


def test_voicemail_hangs_up_in_silence() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(speaker="voicemail")]), sent)
    run(turn(agent, "Please leave a message after the tone."))
    assert said(sent) == [] and agent.ended == "voicemail" and sent[-1]["type"] == "end"


def test_spanish_greeting_switches_language_and_opens_in_spanish() -> None:
    sent: list[dict[str, Any]] = []
    spanish = CaseInSpanish(
        description="un hombre mayor de unos ochenta años, con chaqueta azul y bastón",
        last_seen="cerca de la 24 y Mission hace unos veinte minutos",
        callback_number="cinco cinco cinco, cero uno dos tres",
        camera_since="las tres",
    )
    client = FakeGenAI(
        [read(language="es"), Reply(spanish), read(language="es", saw="yes", minutes_ago=5)]
    )
    agent = make_agent(client, sent)

    async def go() -> None:
        await turn(agent, "¿Bueno?")
        await turn(agent, "Sí, hace cinco minutos.")

    run(go())
    assert sent[0]["type"] == "language" and sent[0]["ttsLanguage"] == "es-US"
    lines = said(sent)
    assert lines[0].startswith("Hola, esta es una alerta automática") and "visto" in lines[0]
    assert "chaqueta azul" in lines[0]
    assert lines[1] == "¿Hacia dónde iba?"


def test_interrupt_cancels_the_turn_and_keeps_what_was_heard() -> None:
    sent: list[dict[str, Any]] = []
    client = FakeGenAI([Reply(CallRead(saw="yes"), delay=5.0), read(saw="yes", minutes_ago=3)])
    agent = make_agent(client, sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await agent.on_prompt("Yes I")
        await asyncio.sleep(0.05)
        # They cut in near the end of the opener; Twilio drops the spaces after periods.
        await agent.on_interrupt(heard.replace(". ", "."))
        await turn(agent, "Yes I saw him three minutes ago")

    heard = agent.opener[: agent.opener.index(" in the last")]
    run(go())
    assert ("us (cut off)", heard) in agent.transcript
    assert said(sent)[1] == "Which way was he heading?"


def test_an_answer_that_starts_just_after_the_line_is_not_a_cut_in() -> None:
    # Twilio may report it as an interrupt with the whole line heard.
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(saw="yes", minutes_ago=3)]), sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await agent.on_interrupt(agent.opener.replace(". ", "."))
        await turn(agent, "Yes I saw him three minutes ago")

    run(go())
    assert not [w for w, _ in agent.transcript if w == "us (cut off)"]
    assert agent.described
    assert said(sent)[1] == "Which way was he heading?"


def test_a_line_none_of_which_played_leaves_the_transcript() -> None:
    # 18 Dec call: "Yes." came as its own prompt while the clerk was still talking, so
    # Twilio cut our next question before any of it played.
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(saw="yes"), read(saw="yes", minutes_ago=7)]), sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "Yes.")
        await agent.on_interrupt("")
        await turn(agent, "An older lady walked past my door maybe 7 minutes ago.")

    run(go())
    assert said(sent)[1] == "About how many minutes ago was that?"
    assert ("us", said(sent)[1]) not in agent.transcript
    assert said(sent)[2] == "Which way was he heading?"


def cut_in_then_ask_who(agent: CallAgent, heard: str) -> None:
    async def go() -> None:
        await turn(agent, "Hello")
        await agent.on_interrupt(heard)
        await turn(agent, "Sorry, who's this?")

    run(go())


WHO = "This is the Mission Police District, case one zero four two."


def test_a_cut_in_before_the_description_ends_repeats_it_with_the_question() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(asked=True, answer=WHO)]), sent)
    # 17 Dec video take: the clerk cut in at "...wearing a".
    cut_in_then_ask_who(
        agent,
        "Hello, this is an automated missing-person alert.We're looking for Harold, "
        "an older man in his eighties, wearing a",
    )
    assert said(sent)[-1] == f"{WHO} {agent.line('describe')} {agent.line('seen?')}"
    assert "last seen near 24th and Mission" in said(sent)[-1] and agent.described


def test_a_cut_in_after_the_description_does_not_repeat_it() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(asked=True, answer=WHO)]), sent)
    heard = agent.opener[: agent.opener.index("Have you seen")]
    cut_in_then_ask_who(agent, heard)
    assert said(sent)[-1] == f"{WHO} Have you seen anyone like that in the last half hour?"


def test_a_child_description_repeated_after_a_cut_in_keeps_the_autism_note() -> None:
    from dataclasses import replace

    leo = replace(BRIEF, person_name="Leo", description="a boy of about eight", kind="autism_child")
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([read(asked=True, answer=WHO)]), sent, leo)
    cut_in_then_ask_who(agent, "Hello, this is an automated missing-child alert.")
    assert "Leo is autistic and may not answer to his name." in said(sent)[-1]
    assert said(sent)[-1].endswith("Have you seen a child like that in the last half hour?")


def test_a_stalled_reading_is_hedged_and_the_first_answer_wins() -> None:
    sent: list[dict[str, Any]] = []
    stalled = Reply(CallRead(saw="no"), delay=30.0)
    client = FakeGenAI([stalled, read(saw="yes", minutes_ago=3)])  # "Hello" needs no reading
    agent = make_agent(client, sent)
    agent.hedge_after_s = 0.05

    async def go() -> float:
        await turn(agent, "Hello")
        t0 = time.monotonic()
        await turn(agent, "Yes I saw him three minutes ago")
        return time.monotonic() - t0

    took = run(go())
    assert took < 1.0 and len(client.calls) == 2
    assert said(sent)[1] == "Which way was he heading?"  # from the duplicate, not the stall


def test_readings_that_never_come_end_the_call_gracefully() -> None:
    sent: list[dict[str, Any]] = []
    slow = [Reply(CallRead(saw="no"), delay=30.0) for _ in range(3)]
    client = FakeGenAI(slow)
    agent = make_agent(client, sent)
    agent.hedge_after_s, agent.read_timeout_s = 0.05, 0.3

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "Yes")

    run(go())
    assert len(client.calls) == 3  # three tries, then it gives up
    assert agent.ended == "agent_error" and said(sent)[-1].startswith("Sorry, I'm having trouble")


def test_model_failure_ends_call_gracefully_instead_of_silence() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([Reply(error=RuntimeError("upstream 503"))]), sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "Yes")

    run(go())
    assert agent.ended == "agent_error" and sent[-1]["type"] == "end"
    assert "please call five five five" in said(sent)[-1]


def test_blocked_reply_ends_call_politely() -> None:
    sent: list[dict[str, Any]] = []
    agent = make_agent(FakeGenAI([Reply(blocked=True)]), sent)

    async def go() -> None:
        await turn(agent, "Hello")
        await turn(agent, "something")

    run(go())
    assert agent.ended == "refused" and sent[-1]["type"] == "end"


def test_report_to_outcome_maps_sighting_and_watch() -> None:
    from searchlight.live.bridge import report_to_outcome

    r = CallReport(
        reached_person=True,
        saw_person="yes",
        minutes_ago=10,
        heading="north",
        top_color="blue",
        age_band="75_plus",
        will_watch=True,
        summary="saw him",
    )
    o = report_to_outcome(r, 7, t_call_end=3000.0)
    assert o.saw is True and o.t_seen == 2400.0 and o.t_seen_sigma == 210.0
    assert abs((o.bearing or 0) - 1.5708) < 1e-3 and o.watch_until == 4800.0
    assert o.reported_attrs["top_color"] == "blue"
    no = report_to_outcome(
        CallReport(reached_person=True, saw_person="no", looked_outside_now=True, summary="no"),
        7,
        3000.0,
    )
    assert no.saw is False and no.looked_now is True and no.t_seen is None
    vm = report_to_outcome(
        CallReport(reached_person=False, saw_person="not_asked", summary="voicemail"), 7, 3000.0
    )
    assert vm.answered is False
