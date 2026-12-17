from __future__ import annotations

import json

import pytest

from searchlight.live.relay import (
    Dtmf,
    Interrupt,
    Prompt,
    Setup,
    connect_twiml,
    end_session,
    parse_inbound,
    send_digits,
    text_token,
)


def test_parse_inbound_messages() -> None:
    s = parse_inbound(
        json.dumps(
            {
                "type": "setup",
                "sessionId": "VX1",
                "callSid": "CA1",
                "from": "+1",
                "to": "+2",
                "direction": "outbound-api",
                "customParameters": {"case": "c1", "place": "17"},
            }
        )
    )
    assert isinstance(s, Setup) and s.custom_parameters["place"] == "17"
    p = parse_inbound('{"type":"prompt","voicePrompt":"Hello?","lang":"en-US","last":true}')
    assert isinstance(p, Prompt) and p.voice_prompt == "Hello?"
    i = parse_inbound(
        '{"type":"interrupt","utteranceUntilInterrupt":"Hi this","durationUntilInterruptMs":460}'
    )
    assert isinstance(i, Interrupt) and i.duration_until_interrupt_ms == 460
    assert isinstance(parse_inbound('{"type":"dtmf","digit":"1"}'), Dtmf)


def test_outbound_messages_are_valid_json() -> None:
    assert json.loads(text_token(" Hi", last=False))["token"] == " Hi"  # untrimmed
    assert json.loads(send_digits("1w2#"))["digits"] == "1w2#"
    with pytest.raises(ValueError):
        send_digits("12a")
    assert json.loads(json.loads(end_session("voicemail"))["handoffData"])["reason"] == "voicemail"


def test_connect_twiml_round_trips_through_xml_parser() -> None:
    import xml.etree.ElementTree as ET

    x = connect_twiml("wss://h/relay", "https://h/act?a=1&b=2", {"case": "x\"y'z<"})
    root = ET.fromstring(x)
    connect = root.find("Connect")
    assert connect is not None and connect.get("action") == "https://h/act?a=1&b=2"
    relay = connect.find("ConversationRelay")
    assert relay is not None and relay.get("url") == "wss://h/relay"
    assert relay.get("welcomeGreeting") is None  # nothing plays into voicemail
    param = relay.find("Parameter")
    assert param is not None and param.get("value") == "x\"y'z<"
