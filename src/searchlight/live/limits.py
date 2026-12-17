"""Spending and load limits for a public demo.

Everything a visitor can trigger costs either money (Twilio minutes, Gemini tokens) or
server time (a particle filter per search). These limits keep a public link safe:

- searches per visitor per hour, and searches running at once;
- browser-call tokens only while that search's shop is actually ringing;
- a daily budget of real calls and of Gemini tokens: when it is spent, the judge's shop
  is simulated like every other shop instead of ringing;
- a maximum length per real call.

Counts live in memory: a restart resets them, which errs towards spending at most one
extra day's budget. Every limit can be changed with an environment variable.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class LimitConfig:
    searches_per_visitor_per_hour: int = 6
    max_active_searches: int = 8
    tokens_per_visitor_per_hour: int = 10
    real_calls_per_day: int = 150
    rings_per_number_per_day: int = 3  # one stranger's phone can't be rung over and over
    llm_tokens_per_day: int = 2_000_000
    profiles_per_visitor_per_hour: int = 10
    max_profiles: int = 1000  # photos are up to 5 MB each
    max_call_s: float = 180.0
    idle_stop_s: float = 120.0
    # How many reverse proxies sit in front of the app and append to X-Forwarded-For
    # (0 when run directly).
    proxy_hops: int = 0

    @classmethod
    def from_env(cls) -> LimitConfig:
        """Defaults, overridden by SEARCHLIGHT_<FIELD NAME IN CAPITALS>, read at startup."""
        out = {}
        for name in cls.__dataclass_fields__:
            raw = os.environ.get(f"SEARCHLIGHT_{name.upper()}")
            if raw is not None:
                out[name] = type(getattr(cls(), name))(raw)
        return cls(**out)


class SlidingWindow:
    """At most ``limit`` events per key in any ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float = 3600.0) -> None:
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        q = self._hits[key]
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


@dataclass
class DailyBudget:
    """Real calls and LLM tokens spent today (UTC)."""

    calls_per_day: int
    tokens_per_day: int
    day: str = field(default_factory=lambda: datetime.now(UTC).date().isoformat())
    calls: int = 0
    tokens: int = 0

    def _roll(self) -> None:
        today = datetime.now(UTC).date().isoformat()
        if today != self.day:
            self.day, self.calls, self.tokens = today, 0, 0

    def can_call(self) -> bool:
        self._roll()
        return self.calls < self.calls_per_day and self.tokens < self.tokens_per_day

    def note_call(self) -> None:
        self._roll()
        self.calls += 1

    def note_tokens(self, n: int) -> None:
        self._roll()
        self.tokens += n


def client_ip(headers: dict[str, str], peer: str | None, proxy_hops: int) -> str:
    """The visitor's address. Behind ``proxy_hops`` trusted proxies, the right-most
    entries of X-Forwarded-For were added by them; anything further left was sent by
    the client and can be forged, so it is not trusted."""
    if proxy_hops > 0:
        parts = [p.strip() for p in headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= proxy_hops:
            return parts[-proxy_hops]
    return peer or "unknown"
