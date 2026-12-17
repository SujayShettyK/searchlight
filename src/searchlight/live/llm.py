"""Gemini on Vertex AI: client factory and model settings.

    SEARCHLIGHT_VERTEX_PROJECT=<your personal GCP project id>      (required)
    SEARCHLIGHT_VERTEX_LOCATION=global                             (optional)
    SEARCHLIGHT_GEMINI_MODEL=<model id from scripts/list_models.py> (required)
    SEARCHLIGHT_GEMINI_THINKING=off|low|<budget tokens>            (optional, default off)
    GOOGLE_APPLICATION_CREDENTIALS=<adc json>  (optional: keep work credentials apart)

Kept cheap on purpose: Gemini is used only for live phone calls (one streamed reply per
turn) and one structured extraction per call; simulated businesses cost nothing.
"""

from __future__ import annotations

import os

from google import genai
from google.genai import types

Client = genai.Client


class LLMConfigError(RuntimeError):
    pass


def make_client() -> Client:
    project = os.environ.get("SEARCHLIGHT_VERTEX_PROJECT", "")
    if not project:
        raise LLMConfigError("SEARCHLIGHT_VERTEX_PROJECT is not set")
    location = os.environ.get("SEARCHLIGHT_VERTEX_LOCATION", "global")
    return genai.Client(vertexai=True, project=project, location=location)


def model_name() -> str:
    name = os.environ.get("SEARCHLIGHT_GEMINI_MODEL", "")
    if not name:
        raise LLMConfigError("SEARCHLIGHT_GEMINI_MODEL is not set (see scripts/list_models.py)")
    return name


def thinking_config() -> types.ThinkingConfig | None:
    """Thinking adds latency and cost on a phone call; off by default. Models differ in
    which knob they accept (a token budget or a level), so it is configurable."""
    v = os.environ.get("SEARCHLIGHT_GEMINI_THINKING", "off").strip().lower()
    if v in ("", "default"):
        return None
    if v == "off":
        return types.ThinkingConfig(thinking_budget=0)
    if v.isdigit():
        return types.ThinkingConfig(thinking_budget=int(v))
    return types.ThinkingConfig(thinking_level=v)
