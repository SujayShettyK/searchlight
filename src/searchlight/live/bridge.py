"""Turn an extracted ``CallReport`` (what the person said) into a ``CallOutcome`` (what
the search engine consumes), on the case clock."""

from __future__ import annotations

from searchlight.engine.case import CallOutcome
from searchlight.live.agent import HEADING_BEARING, CallReport, to_attrs

WATCH_S = 1800.0


def report_to_outcome(r: CallReport, place_id: int, t_call_end: float) -> CallOutcome:
    o = CallOutcome(place_id=place_id, t_call=t_call_end, answered=r.reached_person)
    if not r.reached_person:
        return o
    if r.saw_person == "yes":
        o.saw = True
        if r.minutes_ago is not None:
            ago = max(r.minutes_ago, 0.0) * 60.0
            o.t_seen = t_call_end - ago
            # People round ("ten minutes ago"); uncertainty grows with elapsed time.
            o.t_seen_sigma = max(120.0, 0.35 * ago)
        else:
            o.t_seen = t_call_end - 600.0
            o.t_seen_sigma = 900.0
        o.bearing = HEADING_BEARING.get(r.heading)
        o.reported_attrs = to_attrs(r)
    elif r.saw_person == "no":
        o.saw = False
        o.looked_now = r.looked_outside_now
    if r.will_watch:
        o.watch_until = t_call_end + WATCH_S
    return o
