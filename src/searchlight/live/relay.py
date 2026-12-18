"""Twilio ConversationRelay wire protocol and TwiML builders.

Message shapes follow twilio.com/docs/voice/conversationrelay/websocket-messages
(fetched 2026-12-13; see docs/twilio-spec.md). Inbound messages are validated with
pydantic; outbound ones are built by small functions so a typo can't produce a
malformed message (Twilio closes the socket after ten).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal
from xml.sax.saxutils import quoteattr

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _In(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class Setup(_In):
    type: Literal["setup"]
    session_id: str = Field(alias="sessionId")
    call_sid: str = Field(alias="callSid")
    from_: str = Field("", alias="from")
    to: str = ""
    direction: str = ""
    custom_parameters: dict[str, str] = Field(default_factory=dict, alias="customParameters")


class Prompt(_In):
    type: Literal["prompt"]
    voice_prompt: str = Field(alias="voicePrompt")
    lang: str = "en-US"
    last: bool = True


class Interrupt(_In):
    type: Literal["interrupt"]
    utterance_until_interrupt: str = Field("", alias="utteranceUntilInterrupt")
    duration_until_interrupt_ms: int = Field(0, alias="durationUntilInterruptMs")


class Dtmf(_In):
    type: Literal["dtmf"]
    digit: str


class Info(_In):
    type: Literal["info"]
    name: str = ""
    value: Any = None


class RelayError(_In):
    type: Literal["error"]
    description: str = ""


Inbound = Annotated[
    Setup | Prompt | Interrupt | Dtmf | Info | RelayError, Field(discriminator="type")
]
_inbound = TypeAdapter(Inbound)


def parse_inbound(raw: str | bytes) -> Inbound:
    return _inbound.validate_json(raw)


# ---------------------------------------------------------------------------- outbound
def text_token(
    token: str, last: bool, *, lang: str | None = None, interruptible: bool = True
) -> str:
    """One streamed LLM token. Send tokens untrimmed; ``last=True`` closes the turn."""
    msg: dict[str, Any] = {
        "type": "text",
        "token": token,
        "last": last,
        "interruptible": interruptible,
    }
    if lang:
        msg["lang"] = lang
    return json.dumps(msg)


def send_digits(digits: str) -> str:
    allowed = set("0123456789w#*")
    if not digits or not set(digits) <= allowed:
        raise ValueError(f"invalid DTMF digits {digits!r}")
    return json.dumps({"type": "sendDigits", "digits": digits})


def switch_language(lang: str) -> str:
    return json.dumps({"type": "language", "ttsLanguage": lang, "transcriptionLanguage": lang})


def end_session(reason: str, **extra: Any) -> str:
    return json.dumps({"type": "end", "handoffData": json.dumps({"reason": reason, **extra})})


# ---------------------------------------------------------------------------- TwiML
def connect_twiml(
    ws_url: str,
    action_url: str,
    params: dict[str, str],
    *,
    language: str = "en-US",
    voice: str | None = None,
    hints: str = "",
) -> str:
    """TwiML that connects a call to our agent. No welcomeGreeting: on outbound calls
    the agent waits to hear a human, so nothing plays into a voicemail greeting."""
    attrs = {
        "url": ws_url,
        "language": language,
        "dtmfDetection": "true",
        "interruptible": "any",
        "interruptSensitivity": "medium",
        # Twilio's default, "none", drops what the caller says while it thinks the agent
        # is speaking, and that lasts past the end of our audio: on every test call the
        # first words of a reply given 1.4 s after a question were lost ("No, I can't
        # see her any more" came through as "see her anymore."; "She was heading south"
        # as nothing). A cut-in mid-line, which interrupts, was always kept whole.
        "reportInputDuringAgentSpeech": "speech",
        # Not turnDetection="true": on a real call (17 Dec 2026) it returned nothing at
        # all for a short answer ("She was heading south"), twice, where the default
        # silence timer had returned part of it. Misses are caught by the server's
        # silence watch (server.watch_silence), which asks again.
    }
    if voice:
        attrs["voice"] = voice
    if hints:
        attrs["hints"] = hints
    a = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
    p = "".join(f"<Parameter name={quoteattr(k)} value={quoteattr(v)}/>" for k, v in params.items())
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response>'
        f"<Connect action={quoteattr(action_url)}><ConversationRelay {a}>"
        f"{p}</ConversationRelay></Connect></Response>"
    )


def voicemail_twiml(message: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response>'
        f"<Say>{_esc(message)}</Say><Hangup/></Response>"
    )


def hangup_twiml() -> str:
    return '<?xml version="1.0" encoding="UTF-8"?><Response><Hangup/></Response>'


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
