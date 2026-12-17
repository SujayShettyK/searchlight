"""Who is missing: the assumptions that depend on the person, in one place.

A subject model fixes the walking prior, the town features the person is drawn to, the
description model (base rates among passers-by, witness accuracy), what a mistaken
sighting looks like, and how long the family searches before calling. The engine, the
simulated incidents and the live demo all take it from here.

``DEMENTIA`` is the default and is exactly what the published evaluation used.
``AUTISM_CHILD`` is calibrated in docs/calibration.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from searchlight.engine.matching import (
    ACCURACY,
    BASE_RATES,
    CHILD_ACCURACY,
    CHILD_BASE_RATES,
    Description,
)
from searchlight.engine.motion import AUTISM_CHILD as AUTISM_CHILD_MOTION
from searchlight.engine.motion import MotionParams

SubjectKind = Literal["dementia", "autism_child"]


@dataclass(frozen=True)
class SubjectModel:
    kind: SubjectKind
    motion: MotionParams
    base_rates: dict[str, dict[str, float]]
    accuracy: dict[str, float]
    attractor: str | None  # the town's attractors.json key the person is drawn to
    lookalike_ages: tuple[str, ...]  # age bands of someone mistaken for the person
    report_delay_s: float  # from last seen to the search starting

    def describe(self, attrs: dict[str, str], clutter_match: float = 0.0) -> Description:
        return Description(attrs, self.base_rates, self.accuracy, clutter_match)


DEMENTIA = SubjectModel(
    kind="dementia",
    motion=MotionParams(),
    base_rates=BASE_RATES,
    accuracy=ACCURACY,
    attractor=None,
    lookalike_ages=("60_74", "75_plus"),
    report_delay_s=1200.0,  # the family searched about 15 minutes, then called
)

AUTISM_CHILD = SubjectModel(
    kind="autism_child",
    motion=AUTISM_CHILD_MOTION,
    base_rates=CHILD_BASE_RATES,
    accuracy=CHILD_ACCURACY,
    attractor="water",  # drowning is most deaths of children with autism who wander
    lookalike_ages=("child",),
    # Assumption: parents call sooner for a young child (NCMEC advises calling at once).
    report_delay_s=600.0,
)

SUBJECTS: dict[str, SubjectModel] = {m.kind: m for m in (DEMENTIA, AUTISM_CHILD)}
