"""How strongly a witness description points to the missing person.

Naive-Bayes likelihood ratio over reported attributes::

    LR = prod_a  P(witness reports value v_a | it was the subject)
                 / P(witness reports value v_a | it was some other passer-by)

Witnesses are imperfect: when they saw the subject they report an attribute correctly
with probability ``accuracy`` (and otherwise any other value). Unreported attributes
contribute 1.

The denominator is the person a witness reports *by mistake*. That is not a random
passer-by: witnesses report someone because they resembled the description they were
given, so a mistaken report matches the description far more often than street base
rates would suggest (a selection effect). With ``clutter_match`` = q, each attribute of
a mistaken report matches the description with probability q and otherwise follows the
street base rates. q = 0 is the naive model (street base rates), which makes a mistaken
sighting look like strong evidence. No published number exists for q; the default is an
assumption tested by sensitivity runs (docs/calibration.md).

Base rates here are coarse priors for a US city street and are documented as
assumptions; the evaluation varies them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# P(value) among adults a witness might notice. Each table sums to ~1.
BASE_RATES: dict[str, dict[str, float]] = {
    "sex": {"male": 0.5, "female": 0.5},
    "age_band": {"under_30": 0.35, "30_59": 0.42, "60_74": 0.15, "75_plus": 0.08},
    "top_color": {
        "black": 0.30,
        "blue": 0.15,
        "grey": 0.14,
        "white": 0.10,
        "brown": 0.07,
        "green": 0.07,
        "red": 0.06,
        "other": 0.11,
    },
    "headwear": {"none": 0.70, "cap": 0.18, "hat": 0.07, "beanie": 0.05},
    "walking_aid": {"none": 0.95, "cane": 0.035, "walker": 0.015},
    "appears_lost": {"no": 0.97, "yes": 0.03},
}

# How often a witness who really saw the subject reports this attribute correctly.
ACCURACY: dict[str, float] = {
    "sex": 0.97,
    "age_band": 0.70,
    "top_color": 0.75,
    "headwear": 0.75,
    "walking_aid": 0.85,
    # People with dementia often do not look lost to strangers.
    "appears_lost": 0.55,
}


# A young child (the child-with-autism profile). Same street, so clothing tables are
# shared; ages gain a "child" band. Assumptions, not data: children are about a tenth
# of the people a witness might notice on a commercial street, and an adult reports a
# child as a child almost always. Walking aids do not apply.
CHILD_BASE_RATES: dict[str, dict[str, float]] = {
    "sex": BASE_RATES["sex"],
    "age_band": {"child": 0.10, "under_30": 0.31, "30_59": 0.38, "60_74": 0.14, "75_plus": 0.07},
    "top_color": BASE_RATES["top_color"],
    "headwear": BASE_RATES["headwear"],
    "appears_lost": BASE_RATES["appears_lost"],
}
CHILD_ACCURACY: dict[str, float] = {**ACCURACY, "age_band": 0.9}


@dataclass(frozen=True, slots=True)
class Description:
    attrs: dict[str, str] = field(default_factory=dict)
    # The description model of the person's profile (dementia by default).
    base_rates: dict[str, dict[str, float]] = field(default_factory=lambda: BASE_RATES)
    accuracy: dict[str, float] = field(default_factory=lambda: ACCURACY)
    clutter_match: float = 0.0  # q: how often a mistaken report matches the description

    def feature_lr(self, reported: dict[str, str | None], clamp: float = 1e4) -> float:
        lr = 1.0
        for attr, value in reported.items():
            if value is None or attr not in self.base_rates or attr not in self.attrs:
                continue
            table = self.base_rates[attr]
            acc = self.accuracy[attr]
            truth = self.attrs[attr]
            # A mistaken report: matches the description (looks lost, for that one)
            # with probability q, else street base rates.
            described = "yes" if attr == "appears_lost" else truth
            q = self.clutter_match
            base = q * (value == described) + (1 - q) * table.get(value, table.get("other", 0.05))
            if attr == "appears_lost":
                # Asymmetric: subject looks lost with prob ``acc``; reporting "no" is weak.
                p_subj = acc if value == "yes" else 1.0 - acc
            else:
                p_subj = acc if value == truth else (1.0 - acc) / max(len(table) - 1, 1)
            lr *= p_subj / base
        return float(min(max(lr, 1.0 / clamp), clamp))
