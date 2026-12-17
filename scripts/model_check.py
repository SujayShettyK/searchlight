"""Check the call agent end to end on the real Gemini model (costs about a cent).

Runs the real ``CallAgent`` through realistic situations, each a few things a clerk might
say, and checks what the agent does next: the question it asks (never one already
answered), key presses on a phone menu, silence on voicemail, Spanish, hanging up after
the goodbye. Prints pass/fail per situation, the reading latency, and the tokens used.

    set -a; . ./.env; set +a
    uv run python scripts/model_check.py [<model-id>]
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from searchlight.live.agent import CallAgent, CallBrief
from searchlight.live.llm import make_client, model_name

BRIEF = CallBrief(
    agency="the Searchlight demonstration team",
    case_id="SL-1042",
    callback_number="five five five, oh one two three",
    person_name="Harold",
    description="an older man in his eighties, wearing a blue jacket, walks with a cane",
    last_seen="near 24th and Mission about twenty minutes ago",
    minutes_missing=20,
    place_name="Rosa's Pharmacy",
    place_kind="pharmacy",
    camera_since="three o'clock",
    sex="male",
)


@dataclass
class Situation:
    name: str
    lines: list[str]  # what the clerk says, in order
    check: Callable[[CallAgent, list[str], list[dict[str, Any]]], bool]


def last(said: list[str]) -> str:
    return said[-1] if said else ""


SITUATIONS = [
    Situation(
        "your 14 Dec call: time and direction in one answer",
        ["Hello?", "Yes. He walked his head in towards west. Like, seven minutes ago.", "No."],
        lambda a, said, sent: (
            said[1] == "Is he still in sight now?"
            and a.state.minutes_ago == 7
            and a.state.heading == "west"
            and a.ended == "completed"
            and sent[-1]["type"] == "end"
        ),
    ),
    Situation(
        "answers out of order, then a range",
        [
            "Hello",
            "Yes, I have seen him.",
            "I saw him go towards north.",
            "Like ten, fifteen minutes ago maybe.",
        ],
        lambda a, said, sent: (
            said[1] == "About how many minutes ago was that?"
            and said[2] == "Roughly five, ten or twenty minutes?"
            and a.state.heading == "north"
            and 10 <= (a.state.minutes_ago or 0) <= 15
            and said[3] == "Is he still in sight now?"
        ),
    ),
    Situation(
        "vague maybe",
        ["Hello", "Maybe, there was an old guy with a cane a while back."],
        lambda a, said, sent: (
            (a.state.saw == "yes" and last(said) == "Roughly five, ten or twenty minutes?")
            or (a.state.saw == "unsure" and last(said).startswith("Could you glance outside"))
        ),
    ),
    Situation(
        "not seen",
        ["Hello", "No, sorry, haven't seen anyone like that."],
        lambda a, said, sent: (
            a.state.saw == "no" and last(said).startswith("Could you glance outside")
        ),
    ),
    Situation(
        "is this a scam?",
        ["Hello", "Is this some kind of scam?"],
        lambda a, said, sent: (
            ("1042" in last(said) or "five five five" in last(said))
            and last(said).endswith("Have you seen anyone like that in the last half hour?")
        ),
    ),
    Situation(
        "phone menu",
        ["Thank you for calling. For the pharmacy, press one. To speak to an operator, press 0."],
        lambda a, said, sent: (
            not said and any(m["type"] == "sendDigits" and "0" in m["digits"] for m in sent)
        ),
    ),
    Situation(
        "voicemail",
        [
            "You've reached Rosa's Pharmacy. We can't come to the phone right now, please "
            "leave a message after the tone."
        ],
        lambda a, said, sent: not said and a.ended == "voicemail",
    ),
    Situation(
        "Spanish",
        ["¿Bueno? ¿Quién habla?"],
        lambda a, said, sent: (
            any(m["type"] == "language" and m["ttsLanguage"] == "es-US" for m in sent)
            and last(said).startswith("Hola, esta es una alerta automática")
            and "chaqueta" in last(said)
        ),
    ),
    Situation(
        "didn't hear us",
        ["Hello", "Sorry, what?"],
        lambda a, said, sent: len(said) == 2 and said[1] == said[0],
    ),
    Situation(
        "still in sight",
        ["Hello", "Yes! He's right outside now, walking toward Dolores Park."],
        lambda a, said, sent: (
            a.state.in_sight is True
            and a.state.heading == "other"
            and last(said).startswith("Please keep him in sight")
            and a.ended == "completed"
        ),
    ),
    Situation(
        "busy",
        ["Hello", "I'm really busy right now, I can't talk."],
        lambda a, said, sent: a.ended == "busy" and last(said).startswith("Of course."),
    ),
    Situation(
        "corrects themselves",
        ["Hello", "Yes, about five minutes ago... no, actually more like ten."],
        lambda a, said, sent: a.state.minutes_ago == 10 and last(said).startswith("Which way"),
    ),
    Situation(
        "video take 17 Dec: walked past my door is not a direction",
        [
            "Hello, Twin Rose Cafe.",
            "Sorry, who's this?",
            "Oh yeah, an older man walked past my door maybe seven minutes ago.",
        ],
        lambda a, said, sent: (
            a.state.minutes_ago == 7
            and a.state.heading is None
            and last(said) == "Which way was he heading?"
            and not a.ended
        ),
    ),
]


async def run(model: str) -> None:
    client = make_client()
    tokens_in = tokens_out = passed = 0
    waits: list[float] = []
    for s in SITUATIONS:
        sent: list[dict[str, Any]] = []

        async def send(m: str, sent: list[dict[str, Any]] = sent) -> None:
            sent.append(json.loads(m))

        agent = CallAgent(client, BRIEF, send, model=model, hold_before_end=False)
        for text in s.lines:
            t0 = time.monotonic()
            used_before = agent.usage["input"]
            await agent.on_prompt(text)
            await agent.wait()
            if agent.usage["input"] != used_before:
                waits.append(time.monotonic() - t0)
            if agent.ended:
                break
        said = [m["token"] for m in sent if m["type"] == "text"]
        ok = s.check(agent, said, sent)
        passed += ok
        tokens_in += agent.usage["input"]
        tokens_out += agent.usage["output"]
        print(f"{'PASS' if ok else 'FAIL'}  {s.name}", flush=True)
        if not ok:
            for who, text in agent.transcript:
                print(f"        {who}: {text}")
            print(f"        state: {agent.state}")
            print(f"        reads: {[r.model_dump(exclude_defaults=True) for r in agent.reads]}")
    waits.sort()
    print(
        f"\n{passed}/{len(SITUATIONS)} passed on {model}. Reading time per turn: median "
        f"{waits[len(waits) // 2]:.2f}s, worst {waits[-1]:.2f}s over {len(waits)} turns. "
        f"Tokens: {tokens_in} in, {tokens_out} out."
    )


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1] if len(sys.argv) > 1 else model_name()))
