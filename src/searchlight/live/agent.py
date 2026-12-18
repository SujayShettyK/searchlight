"""The AI on each phone call (Gemini on Vertex AI).

One ``CallAgent`` per call. Code drives the call's script; the model only *understands*
what the person says. Each time they speak, Gemini reads the whole call so far into a
typed form (``CallRead``: did they see him, how long ago, which way, is he still in
sight, did they ask something). Code merges that into the call's state and picks the
next line, so a question that has been answered is never asked again and every goodbye
hangs up. This is the split production task-oriented voice agents use (LLM dialogue
understanding plus a deterministic flow, as in Rasa CALM and Pipecat Flows): the model
reads messy speech; the script never loses track. One model call per turn.

After the call, ``extract_report`` turns the transcript into a typed ``CallReport``
that the search engine consumes.

Design notes
* Lines are short and spoken. The opener is scripted and costs no model call.
* The person's own questions ("is this a scam?", "what was he wearing?") get a short
  answer from the case facts, written by the model; then the script goes on.
* Phone menus get key presses; voicemail is left in silence (the system leaves a
  recorded message).
* Spanish: the model notices it and the script switches to Spanish lines; the case
  details are translated once, on the first Spanish turn.
* Honesty: the opener says the call is automated; the agent gives the case number and a
  number to verify on request, and never asks for money or personal information.
* Failure: if the model errors or blocks, the person hears a short fallback line and the
  call ends cleanly; it never goes silent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from searchlight.live import relay
from searchlight.live.llm import Client, model_name, thinking_config

log = logging.getLogger("searchlight.agent")

Sex = Literal["male", "female"]
DEMENTIA_CONDITION = "may be confused and may not ask for help"


@dataclass(frozen=True, slots=True)
class CallBrief:
    """Everything the agent needs to know for one call."""

    agency: str  # who the search is run by, e.g. "Mission Police District"
    case_id: str
    callback_number: str  # number to call back with sightings / verify the call
    person_name: str
    description: str  # spoken description, e.g. "81, white, blue jacket, grey cap, cane"
    last_seen: str  # e.g. "near 24th and Mission at 3:05 this afternoon"
    minutes_missing: int
    place_name: str
    place_kind: str  # "pharmacy", "gas station"...
    camera_since: str  # "3 o'clock"
    ask_camera: bool = True
    language: str = "en-US"
    sex: Sex | None = None  # for he/she in the script; None says "they"
    kind: str = "dementia"  # or "autism_child": a child's script (CHILD_LINES)
    condition: str = DEMENTIA_CONDITION  # "{name} ..." in the reader's case facts


# ---------------------------------------------------------------------------- the script
# {was} "was he", {Is} "Is he", {him} "him"; Spanish {obj} "lo"/"la", {seen} "visto"/"vista".
LINES: dict[str, dict[str, str]] = {
    "en": {
        # The opener is intro + describe + seen? (CallAgent.opener).
        "intro": "Hello, this is an automated missing-person alert.",
        "describe": "We're looking for {name}, {description}, last seen {last_seen}.",
        "seen?": "Have you seen anyone like that in the last half hour?",
        "when": "About how many minutes ago was that?",
        "when_examples": "Roughly five, ten or twenty minutes?",
        "heading": "Which way {was} heading?",
        "in_sight": "{Is} still in sight now?",
        "keep_in_sight": (
            "Please keep {him} in sight if you safely can, and call {cb} straight away. "
            "Thank you so much."
        ),
        "thanks_seen": "Thank you, that really helps. If you see {him} again, please call {cb}. "
        "Goodbye.",
        "look": "Could you glance outside now?{camera}",
        "camera": " And if you have a camera facing the street, please check it from "
        "{camera_since} and call us back.",
        "thanks_watch": "Thank you. Please keep an eye out for the next half hour, and call "
        "{cb} if you see {him}. Goodbye.",
        "bye": "Of course. If you see {him}, please call {cb}. Goodbye.",
        "error": "Sorry, I'm having trouble on this line. If you see {name}, please call {cb}. "
        "Thank you.",
        "blocked": "Sorry, I have to end this call. Thank you.",
    },
    "es": {
        "intro": "Hola, esta es una alerta automática de persona desaparecida.",
        "describe": "Buscamos a {name}, {description}, {seen} por última vez {last_seen}.",
        "seen?": "¿Ha visto a alguien así en la última media hora?",
        "when": "¿Hace cuántos minutos fue eso, más o menos?",
        "when_examples": "¿Unos cinco, diez o veinte minutos?",
        "heading": "¿Hacia dónde iba?",
        "in_sight": "¿Todavía {obj} ve?",
        "keep_in_sight": (
            "Si puede hacerlo sin riesgo, no {obj} pierda de vista y llame al {cb} ahora "
            "mismo. Muchas gracias."
        ),
        "thanks_seen": "Gracias, eso nos ayuda mucho. Si {obj} vuelve a ver, llame al {cb}. Adiós.",
        "look": "¿Podría mirar afuera ahora?{camera}",
        "camera": " Y si tiene una cámara que da a la calle, revísela desde {camera_since} y "
        "llámenos.",
        "thanks_watch": "Gracias. Esté atento durante la próxima media hora y llame al {cb} si "
        "{obj} ve. Adiós.",
        "bye": "Claro. Si {obj} ve, llame al {cb}. Adiós.",
        "error": "Perdone, tengo problemas con la línea. Si ve a {name}, llame al {cb}. Gracias.",
        "blocked": "Perdone, tengo que terminar la llamada. Gracias.",
    },
}
# A child with autism: say so and that the child may not answer to their name; never
# chase or grab (it can make the child run, possibly into traffic); check water first,
# since drowning causes most deaths of children with autism who wander (National
# Autism Association; NCMEC's guidance for missing children with autism).
CHILD_LINES: dict[str, dict[str, str]] = {
    "en": {
        "intro": "Hello, this is an automated missing-child alert.",
        "describe": (
            "We're looking for {name}, {description}, last seen {last_seen}. {name} is "
            "autistic and may not answer to {his} name."
        ),
        "seen?": "Have you seen a child like that in the last half hour?",
        "keep_in_sight": (
            "Please stay near {him} calmly, without chasing or grabbing {him}, and call {cb} "
            "straight away. Thank you so much."
        ),
        "look": "Could you glance outside now? If there's any water near you, like a pool or "
        "a pond, please look there first.{camera}",
    },
    "es": {
        "intro": "Hola, esta es una alerta automática de {child_es} desaparecido.",
        "describe": (
            "Buscamos a {name}, {description}, {seen} por última vez {last_seen}. {name} es "
            "autista y puede no responder a su nombre."
        ),
        "seen?": "¿Ha visto a {child_es} así en la última media hora?",
        "keep_in_sight": (
            "Quédese cerca con calma, sin perseguir{obj} ni agarrar{obj}, y llame al {cb} "
            "ahora mismo. Muchas gracias."
        ),
        "look": "¿Podría mirar afuera ahora? Si hay agua cerca, como una piscina o un "
        "estanque, mire allí primero.{camera}",
    },
}
_EN_PRONOUNS: dict[Sex | None, dict[str, str]] = {
    "male": {"him": "him", "his": "his", "was": "was he", "Is": "Is he"},
    "female": {"him": "her", "his": "her", "was": "was she", "Is": "Is she"},
    None: {"him": "them", "his": "their", "was": "were they", "Is": "Are they"},
}
_ES_PRONOUNS: dict[Sex | None, dict[str, str]] = {
    "male": {"obj": "lo", "seen": "visto", "child_es": "un niño"},
    "female": {"obj": "la", "seen": "vista", "child_es": "una niña"},
    None: {"obj": "lo", "seen": "visto", "child_es": "un niño"},
}
SILENCE = "(no answer, silence on the line)"  # what the phone bridge passes for silence

# First words that suggest a machine (menu, voicemail) or another language go to the
# model, which recognises them. A plain greeting from a person gets the opener at once.
_MACHINE_CUES = re.compile(
    r"press|menu|extension|leave (a|your) message|after the (tone|beep)|not available|voicemail"
    r"|\b(bueno|hola|diga|d[ií]game|al[oó])\b|¿",
    re.IGNORECASE,
)


_WORDS = re.compile(r"\w+")


# ---------------------------------------------------------------------------- understanding
class CallRead(BaseModel):
    """The listener's reading of the call so far."""

    speaker: Literal["person", "phone_menu", "voicemail"] = Field(
        "person",
        description="Who produced their latest words: a person, an automated phone menu, "
        "or a voicemail greeting or answering machine.",
    )
    menu_keys: str | None = Field(
        None,
        description="Phone menu only: the keys to press to reach a person or the front "
        "desk, e.g. '0'. Digits, * and # only.",
    )
    language: Literal["en", "es"] = Field("en", description="The language they speak.")
    saw: Literal["yes", "no", "unsure"] | None = Field(
        None,
        description="Did they see someone who could be the missing person? 'unsure' if "
        "they might have. Null if they have not answered.",
    )
    minutes_ago: float | None = Field(
        None,
        description="How many minutes before now they saw that person, if they gave a time "
        "in any form: 'just now' is 0, 'a couple of minutes' is 2, 'like seven minutes ago' "
        "is 7, 'a quarter of an hour' is 15. Null if they gave no time.",
    )
    time_vague: bool = Field(
        False,
        description="They answered when, but too vaguely to give minutes ('a while ago', "
        "'earlier', 'not long ago').",
    )
    heading: Literal["north", "south", "east", "west", "other", "dont_know"] | None = Field(
        None,
        description="Which way that person was going, only if they said it: the compass "
        "direction if they named one (map 'northwest' and the like to the nearer of the "
        "four); 'other' if they named where the person was going (a street, a landmark, "
        "'towards the park'); 'dont_know' if they said they did not notice. Walking past, "
        "into or out of a place does not say which way: null. Null if they have not said.",
    )
    still_in_sight: bool | None = Field(
        None,
        description="Can they still see that person right now? Null unless they said so "
        "('walked past ten minutes ago' does not say whether they can see them now).",
    )
    asked: bool = Field(
        False,
        description="Their latest words include a question or concern that needs an answer "
        "before we go on ('is this a scam?', 'who is calling?', 'what was he wearing?').",
    )
    answer: str | None = Field(
        None,
        description="If asked: one or two short spoken sentences answering it, in their "
        "language, from the case facts only. Never a question.",
    )
    repeat: bool = Field(
        False,
        description="Their latest words ask us to repeat, or show they did not hear us "
        "('sorry?', 'what?', 'hello?' right after we spoke).",
    )
    wants_to_end: bool = Field(
        False,
        description="Their latest words say they are busy, want to stop, or are hanging up.",
    )


READ_TEMPLATE = """\
You are listening on an automated missing-person alert call run for {agency}. A fixed \
script does the talking. Your job is to read the call and fill in the form, so the \
script knows what the person has already told us. You never choose what to ask next.

The case
- Missing: {person_name}, {description}. Last seen {last_seen}, about {minutes_missing} \
minutes ago. {person_name} {condition}.
- Case number {case_id}. Callback and verification number: {callback_number}.
- We are calling {place_name}, a {place_kind}.

Reading rules
- Fill each fact from everything the person has said in this call so far, not only \
their latest words. A fact counts as soon as they have said it in any form: "yes, he \
went west, like seven minutes ago" gives saw, minutes_ago and heading at once.
- Use only what the person said. Never guess a fact they have not given.
- speaker, menu_keys, asked, answer, repeat and wants_to_end are about their latest \
words only.
- Answers to their questions are calm and brief. Never ask for money or personal \
details. If they doubt the call is real, give the case number and suggest they verify \
by calling {callback_number}. If the case facts do not cover it, say you don't know.
"""


class CaseInSpanish(BaseModel):
    description: str = Field(description="The person's description, in natural Spanish.")
    last_seen: str = Field(description="Where and when last seen, in natural Spanish.")
    callback_number: str = Field(description="The phone number, spoken in Spanish words.")
    camera_since: str = Field(description="The time phrase, to follow 'desde'.")


@dataclass
class CallState:
    """What the call has established so far, and how often each question was asked."""

    saw: str | None = None
    minutes_ago: float | None = None
    time_vague: bool = False
    heading: str | None = None
    in_sight: bool | None = None
    asks: Counter[str] = field(default_factory=Counter)
    last_line: str = ""

    def merge(self, r: CallRead) -> None:
        """New facts override old ones (people correct themselves); a fact the reader
        left out this time is kept."""
        self.saw = r.saw or self.saw
        self.minutes_ago = r.minutes_ago if r.minutes_ago is not None else self.minutes_ago
        self.time_vague = r.time_vague
        self.heading = r.heading or self.heading
        self.in_sight = r.still_in_sight if r.still_in_sight is not None else self.in_sight
        if self.in_sight and self.minutes_ago is None:
            self.minutes_ago = 0.0  # still in sight: seen just now

    def next_step(self) -> tuple[str, bool]:
        """The next line's key and whether the call ends after it. Each question is
        asked at most twice; an unanswered one is then left for the next."""
        if self.saw is None:
            if self.asks["seen?"] < 2:  # the opener was the first time
                return self._ask("seen?")
            return "thanks_watch", True
        if self.saw == "yes":
            if self.minutes_ago is None and self.asks["when"] < 2:
                if self.time_vague or self.asks["when"]:
                    self.asks["when"] += 1
                    return "when_examples", False
                return self._ask("when")
            if self.heading is None and self.asks["heading"] < 2:
                return self._ask("heading")
            if self.in_sight is None and self.asks["in_sight"] < 2:
                return self._ask("in_sight")
            return ("keep_in_sight" if self.in_sight else "thanks_seen"), True
        if not self.asks["look"]:
            return self._ask("look")
        return "thanks_watch", True

    def _ask(self, key: str) -> tuple[str, bool]:
        self.asks[key] += 1
        return key, False


BLOCKED = {types.FinishReason.SAFETY, types.FinishReason.PROHIBITED_CONTENT}

Send = Callable[[str], Awaitable[None]]


# Tail latency: about 1 in 4 requests to Vertex's global endpoint stalled ~25 s on 17 Dec
# 2026 and then succeeded. A slow request gets a duplicate and the first answer wins
# (hedged requests: Dean & Barroso, "The Tail at Scale", CACM 2013).
async def generate_hedged(
    client: Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    *,
    hedge_after_s: float = 2.0,
    max_requests: int = 3,
    timeout_s: float = 20.0,
) -> Any:
    """The same request, sent again each ``hedge_after_s`` while none has answered (at
    most ``max_requests``); the first success wins and the rest are cancelled. A failed
    request counts as one of the tries. A cancelled duplicate may still be billed."""

    async def once() -> Any:
        return await client.aio.models.generate_content(
            model=model, contents=contents, config=config
        )

    pending: set[asyncio.Task[Any]] = set()
    sent, error = 0, None
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            if sent < max_requests:
                pending.add(asyncio.create_task(once()))
                sent += 1
            elif not pending:
                raise error or TimeoutError("no answer")
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"no answer within {timeout_s:.0f} s")
            wait = min(hedge_after_s, left) if sent < max_requests else left
            done, pending = await asyncio.wait(
                pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED
            )
            for t in done:
                if t.exception() is None:
                    return t.result()
                error = error or t.exception()
    finally:
        for t in pending:
            t.cancel()


@dataclass
class CallAgent:
    client: Client
    brief: CallBrief
    send: Send
    model: str = field(default_factory=model_name)
    # ConversationRelay ends a session at once, so wait for a goodbye to be spoken
    # first. Turn-by-turn calls speak it before hanging up and need no wait.
    hold_before_end: bool = True
    transcript: list[tuple[str, str]] = field(default_factory=list)
    state: CallState = field(default_factory=CallState)
    reads: list[CallRead] = field(default_factory=list)
    language: Literal["en", "es"] = "en"
    opened: bool = False  # the opener has been spoken
    # Whether the person has heard the whole description. A cut-in can stop the opener
    # partway ("...wearing a"); the next question then repeats the description first.
    described: bool = False
    ended: str | None = None
    usage: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    # Model requests are hedged (generate_hedged).
    hedge_after_s: float = 2.0
    max_requests: int = 3
    read_timeout_s: float = 20.0
    _spanish: CaseInSpanish | None = None
    _task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ lines
    def line(self, key: str) -> str:
        b, lang = self.brief, self.language
        es = self._spanish if lang == "es" else None
        values = {
            "name": b.person_name,
            "description": es.description if es else b.description,
            "last_seen": es.last_seen if es else b.last_seen,
            "cb": es.callback_number if es else b.callback_number,
            "camera_since": es.camera_since if es else b.camera_since,
            **_EN_PRONOUNS[b.sex],
            **_ES_PRONOUNS[b.sex],
        }
        camera = LINES[lang]["camera"].format(**values) if b.ask_camera else ""
        child = CHILD_LINES[lang] if b.kind == "autism_child" else {}
        return child.get(key, LINES[lang][key]).format(camera=camera, **values)

    @property
    def opener(self) -> str:
        return f"{self.line('intro')} {self.line('describe')} {self.line('seen?')}"

    @property
    def system(self) -> str:
        b = self.brief
        return READ_TEMPLATE.format(
            agency=b.agency,
            person_name=b.person_name,
            description=b.description,
            last_seen=b.last_seen,
            minutes_missing=b.minutes_missing,
            case_id=b.case_id,
            callback_number=b.callback_number,
            place_name=b.place_name,
            place_kind=b.place_kind,
            condition=b.condition,
        )

    # ------------------------------------------------------------------ events
    async def on_prompt(self, text: str) -> None:
        await self._cancel()
        self.transcript.append(("them", text))
        if not self.opened and not _MACHINE_CUES.search(text):
            # A person said hello (or nothing): open with the exact alert, no model call.
            await self._open()
            return
        if self.opened and text == SILENCE:  # silent twice in a row: leave it there
            await self._say_and_end(self.line("bye"), "no_answer")
            return
        self._task = asyncio.create_task(self._respond())

    async def on_interrupt(self, heard: str) -> None:
        """The person spoke over us; only ``heard`` of our last line reached them. Any
        question they missed is still unanswered, so the script asks it again; if they
        missed part of the description, the next question repeats it first."""
        await self._cancel()
        heard = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", heard)  # Twilio drops the space: "alert.We're"
        cut, describe = self.state.last_line, self.line("describe")
        if len(_WORDS.findall(heard)) >= len(_WORDS.findall(cut)):
            return  # the whole line had played: they started answering just after it
        if heard:
            self.transcript.append(("us (cut off)", heard))
        elif self.transcript and self.transcript[-1] == ("us", cut):
            # None of it played: they were still talking when we sent it.
            self.transcript.pop()
        if describe in cut:
            upto = cut[: cut.index(describe) + len(describe)]
            if len(_WORDS.findall(heard)) < len(_WORDS.findall(upto)):
                self.described = False

    async def on_dtmf(self, digit: str) -> None:
        self.transcript.append(("them", f"[pressed {digit}]"))

    async def close(self) -> None:
        await self._cancel()

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    # ------------------------------------------------------------------ one turn
    async def _cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

    async def _respond(self) -> None:
        try:
            read = await self._read()
            if read is None:
                await self._say_and_end(self.line("blocked"), "refused")
                return
            self.reads.append(read)
            await self._act(read)
        except asyncio.CancelledError:
            raise
        except Exception:  # model/network failure: never leave the person in silence
            log.exception("call agent failed; ending call gracefully")
            await self._say_and_end(self.line("error"), "agent_error")

    async def _read(self) -> CallRead | None:
        """One model call: the whole call so far, read into a ``CallRead``."""
        lines = "\n".join(f"{who.upper()}: {text}" for who, text in self.transcript)
        resp = await self._hedged(
            contents=f"The call so far (US is the script, THEM is the person):\n{lines}",
            config=types.GenerateContentConfig(
                system_instruction=self.system,
                response_mime_type="application/json",
                response_schema=CallRead,
                temperature=0.0,
                max_output_tokens=400,
                thinking_config=thinking_config(),
            ),
        )
        self._count(resp)
        if any(c.finish_reason in BLOCKED for c in (resp.candidates or [])):
            return None
        if not isinstance(resp.parsed, CallRead):
            raise ValueError("the model returned no reading")
        return resp.parsed

    async def _hedged(self, contents: str, config: types.GenerateContentConfig) -> Any:
        return await generate_hedged(
            self.client,
            self.model,
            contents,
            config,
            hedge_after_s=self.hedge_after_s,
            max_requests=self.max_requests,
            timeout_s=self.read_timeout_s,
        )

    async def _act(self, read: CallRead) -> None:
        if read.speaker == "voicemail":
            self.ended = "voicemail"
            await self.send(relay.end_session("voicemail"))
            return
        if read.speaker == "phone_menu":
            keys = re.sub(r"[^0-9*#]", "", read.menu_keys or "")
            if keys:
                await self.send(relay.send_digits(keys))
                self.transcript.append(("us", f"[pressed {keys}]"))
            return  # wait for a person
        if read.language != self.language:
            await self._switch(read.language)
        if not self.opened:
            await self._open()
            return
        if read.wants_to_end:
            await self._say_and_end(self.line("bye"), "busy")
            return
        if read.repeat and not read.asked and self.state.asks["repeat"] < 2:
            self.state.asks["repeat"] += 1
            await self._say(self.state.last_line)
            return
        self.state.merge(read)
        key, end = self.state.next_step()
        answer = (read.answer or "").strip() if read.asked else ""
        describe = "" if self.described or end else self.line("describe")
        text = " ".join(x for x in (answer, describe, self.line(key)) if x)
        if end:
            await self._say_and_end(text, "completed")
        else:
            await self._say(text)

    async def _open(self) -> None:
        self.opened = True
        self.state.asks["seen?"] += 1
        await self._say(self.opener)

    async def _switch(self, lang: Literal["en", "es"]) -> None:
        self.language = lang
        await self.send(relay.switch_language("es-US" if lang == "es" else "en-US"))
        if lang == "es" and self._spanish is None:
            self._spanish = await self._translate()

    async def _translate(self) -> CaseInSpanish:
        b = self.brief
        resp = await self._hedged(
            contents=(
                "Translate these case details into natural spoken Spanish for a phone alert.\n"
                f"description: {b.description}\nlast_seen: {b.last_seen}\n"
                f"callback_number: {b.callback_number}\ncamera_since: {b.camera_since}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CaseInSpanish,
                temperature=0.0,
                thinking_config=thinking_config(),
            ),
        )
        self._count(resp)
        if not isinstance(resp.parsed, CaseInSpanish):
            raise ValueError("translation failed")
        return resp.parsed

    def _count(self, resp: Any) -> None:
        um = resp.usage_metadata
        if um is not None:
            self.usage["input"] += um.prompt_token_count or 0
            self.usage["output"] += (um.candidates_token_count or 0) + (
                um.thoughts_token_count or 0
            )

    async def _say(self, text: str) -> None:
        if self.line("describe") in text:
            self.described = True  # until a cut-in shows otherwise (on_interrupt)
        self.state.last_line = text
        self.transcript.append(("us", text))
        await self.send(relay.text_token(text, last=True))

    async def _say_and_end(self, text: str, reason: str) -> None:
        await self._say(text)
        self.ended = reason
        if self.hold_before_end:  # let the goodbye play (about 2.5 words a second)
            await asyncio.sleep(1.0 + len(text.split()) / 2.5)
        await self.send(relay.end_session(reason))


# ---------------------------------------------------------------------------- extraction
Direction = Literal["north", "south", "east", "west", "unknown"]


class CallReport(BaseModel):
    """What one call established. Every field must be grounded in the transcript."""

    reached_person: bool = Field(description="A human answered and talked with us.")
    saw_person: Literal["yes", "no", "unsure", "not_asked"]
    minutes_ago: float | None = Field(
        None, description="If seen: how many minutes before the call, per the witness."
    )
    where_seen: str | None = Field(None, description="Where exactly, in their words.")
    heading: Direction = "unknown"
    sex: Literal["male", "female"] | None = None
    age_band: Literal["under_30", "30_59", "60_74", "75_plus"] | None = None
    top_color: (
        Literal["black", "blue", "grey", "white", "brown", "green", "red", "other"] | None
    ) = None
    headwear: Literal["none", "cap", "hat", "beanie"] | None = None
    walking_aid: Literal["none", "cane", "walker"] | None = None
    appears_lost: Literal["yes", "no"] | None = None
    looked_outside_now: bool = False
    has_street_camera: Literal["yes", "no", "unknown"] = "unknown"
    will_check_camera: bool = False
    will_watch: bool = Field(False, description="Agreed to keep watching and call back.")
    language: Literal["en", "es", "other"] = "en"
    summary: str = Field(description="One sentence for the search coordinator.")


EXTRACT_PROMPT = """\
Below is the transcript of an automated call to a business during a search for a \
missing person ({person_name}: {description}). Fill in the report strictly from what \
the person on the phone said. Use null/unknown for anything they did not say; do not \
infer clothing or direction they didn't state. "minutes_ago" is relative to the call.

Transcript:
{transcript}
"""


async def extract_report(
    client: Client,
    brief: CallBrief,
    transcript: list[tuple[str, str]],
    model: str | None = None,
) -> CallReport:
    lines = "\n".join(f"{who.upper()}: {text}" for who, text in transcript) or "(no speech)"
    prompt = EXTRACT_PROMPT.format(
        person_name=brief.person_name, description=brief.description, transcript=lines
    )
    resp = await generate_hedged(
        client,
        model or model_name(),
        prompt,
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CallReport,
            temperature=0.0,
            thinking_config=thinking_config(),
        ),
    )
    parsed = resp.parsed
    if isinstance(parsed, CallReport):
        return parsed
    return CallReport(
        reached_person=bool(transcript),
        saw_person="unsure",
        summary="Extraction failed; transcript kept for review.",
    )


HEADING_BEARING = {"east": 0.0, "north": 1.5708, "west": 3.1416, "south": -1.5708}


def to_attrs(r: CallReport) -> dict[str, str | None]:
    return {
        "sex": r.sex,
        "age_band": r.age_band,
        "top_color": r.top_color,
        "headwear": r.headwear,
        "walking_aid": r.walking_aid,
        "appears_lost": r.appears_lost,
    }


def report_json(r: CallReport) -> str:
    return json.dumps(r.model_dump(), indent=1)
