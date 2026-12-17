"""Reports from the phone network and their likelihoods over particle trajectories.

Search theory separates *where the person is* from *whether they would have been
noticed*. A store clerk saying "no" means "I did not notice him", which only lowers the
probability near that store in proportion to how likely the clerk was to notice.

Detection follows the exponential detection function from search theory (Koopman)::

    P(notice | time_in_view = s) = pod_max * (1 - exp(-s / tau))

``pod_max`` caps detection (a distracted cashier never reaches certainty); ``tau`` is
how long someone must be in view to be noticed with probability ~0.63 * pod_max.

Likelihoods, per particle trajectory i:

* NotSeen:  L_i = 1 - P_detect_i
* Seen:     L_i = 1 + P_detect_i * D_i * (LR / alpha - 1)

where ``LR`` is the likelihood ratio of the described features (blue jacket, ~80, looks
lost) for the subject versus someone else a witness would report (matching.py),
``alpha`` the probability that a witness who did *not* see the subject still reports a
similar-looking person, and ``D_i`` the direction-of-travel factor (von Mises, mean 1
over random headings). The "1 +" term keeps every hypothesis alive: a false sighting
can never zero out the truth.

``alpha`` is not known. When the filter learns it (``fa``: one value per particle, see
filter.py), every answered call informs it, and recall reports use the unnormalised
forms, which differ only by factors constant in the path:

* NotSeen:  L_i = (1 - P_detect_i) * (1 - alpha_i)
* Seen:     L_i = alpha_i + P_detect_i * D_i * (LR - alpha_i)

Many sightings that cannot all be true then raise the learned ``alpha`` and weaken the
pull of each, as clutter-rate estimation does in target tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.special import i0e

from searchlight.engine.exposure import exposure
from searchlight.engine.filter import TrajectoryParticleFilter

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]


def window_exposure(
    hist_xy: F32,
    xy: tuple[float, float],
    radius_m: float,
    t_start: float,
    t_end: float,
    dt: float,
) -> NDArray[np.float32]:
    """Seconds each trajectory spent within ``radius_m`` of ``xy`` in ``[t_start, t_end]``,
    clipped to the recorded history."""
    last = hist_xy.shape[0] - 1
    a = int(np.clip(round(max(t_start, 0.0) / dt), 0, last))
    b = int(np.clip(round(t_end / dt), 0, last))
    if b < a or t_end < 0:
        return np.zeros(hist_xy.shape[1], dtype=np.float32)
    return np.asarray(exposure(hist_xy[a : b + 1], np.asarray([xy]), radius_m, dt)[0])


class ObsKind(StrEnum):
    RECALL = "recall"  # "Have you seen him in the last half hour?" (from memory)
    LOOK_NOW = "look_now"  # "Could you step outside and look right now?"
    CAMERA = "camera"  # "Could you check your camera since 3pm?"
    WATCH = "watch"  # "Please keep an eye out for the next 30 minutes and call us"
    PHOTO = "photo"  # sighting confirmed by family from a photo


@dataclass(frozen=True, slots=True)
class DetectionModel:
    pod_max: float
    tau_s: float

    def p(self, time_in_view: NDArray[np.floating]) -> F64:
        s = np.asarray(time_in_view, dtype=np.float64)
        return self.pod_max * (1.0 - np.exp(-s / self.tau_s))


# Assumed detection models per kind of check. These are assumptions, not measurements:
# the evaluation reports sensitivity to them (docs/calibration.md).
DEFAULT_DETECTION: dict[ObsKind, DetectionModel] = {
    ObsKind.RECALL: DetectionModel(pod_max=0.35, tau_s=20.0),
    ObsKind.LOOK_NOW: DetectionModel(pod_max=0.70, tau_s=8.0),
    ObsKind.CAMERA: DetectionModel(pod_max=0.85, tau_s=4.0),
    ObsKind.WATCH: DetectionModel(pod_max=0.55, tau_s=15.0),
    ObsKind.PHOTO: DetectionModel(pod_max=0.98, tau_s=2.0),
}


@dataclass(frozen=True, slots=True)
class NotSeen:
    """A witness at ``xy`` checked ``[t_start, t_end]`` and did not notice the person."""

    place_id: int
    xy: tuple[float, float]
    radius_m: float
    t_start: float
    t_end: float
    kind: ObsKind
    detection: DetectionModel

    @property
    def window(self) -> tuple[float, float]:
        return self.t_start, self.t_end

    def likelihood(self, pf: TrajectoryParticleFilter) -> F64:
        k = pf.k + 1
        return self.likelihood_on(pf.hist_xy[:k], pf.hist_heading[:k], pf.dt, pf.false_alarm)

    def likelihood_on(
        self, hist_xy: F32, hist_heading: F32, dt: float, fa: F64 | None = None
    ) -> F64:
        """Likelihood for every trajectory in ``hist_xy`` (shape ``(K, P, 2)``)."""
        tiv = window_exposure(hist_xy, self.xy, self.radius_m, self.t_start, self.t_end, dt)
        miss = 1.0 - self.detection.p(tiv)
        if fa is not None and self.kind == ObsKind.RECALL:
            return np.asarray(miss * (1.0 - fa), dtype=np.float64)
        return miss

    def flat(self, fa: F64 | None) -> F64 | None:
        """The likelihood of a path that never passed (for reporting how much moved)."""
        return 1.0 - fa if fa is not None and self.kind == ObsKind.RECALL else None


@dataclass(frozen=True, slots=True)
class Seen:
    """A witness reports seeing someone matching the description.

    ``t_seen`` is the estimated time of the sighting with uncertainty ``t_sigma``
    ("about ten minutes ago" -> sigma of several minutes). ``bearing`` is the reported
    direction of travel in radians (None if unknown).
    """

    place_id: int
    xy: tuple[float, float]
    radius_m: float
    t_seen: float
    t_sigma: float
    kind: ObsKind
    detection: DetectionModel
    feature_lr: float
    false_alarm_rate: float = 0.05
    bearing: float | None = None
    bearing_kappa: float = 2.0

    @property
    def window(self) -> tuple[float, float]:
        half = 2.0 * self.t_sigma
        return self.t_seen - half, self.t_seen + half

    def likelihood(self, pf: TrajectoryParticleFilter) -> F64:
        k = pf.k + 1
        return self.likelihood_on(pf.hist_xy[:k], pf.hist_heading[:k], pf.dt, pf.false_alarm)

    def flat(self, fa: F64 | None) -> F64 | None:
        """The likelihood of a path that never passed (for reporting how much moved)."""
        return fa if fa is not None and self.kind == ObsKind.RECALL else None

    def likelihood_on(
        self, hist_xy: F32, hist_heading: F32, dt: float, fa: F64 | None = None
    ) -> F64:
        """Likelihood for every trajectory in ``hist_xy`` (shape ``(K, P, 2)``)."""
        half = max(2.0 * self.t_sigma, dt)
        tiv = window_exposure(
            hist_xy, self.xy, self.radius_m, self.t_seen - half, self.t_seen + half, dt
        )
        pd = self.detection.p(tiv)
        direction = np.ones(hist_xy.shape[1])
        if self.bearing is not None:
            k = int(np.clip(round(self.t_seen / dt), 0, hist_heading.shape[0] - 1))
            delta = hist_heading[k].astype(np.float64) - self.bearing
            kap = self.bearing_kappa
            # von Mises density relative to uniform: exp(k cos d) / I0(k), mean 1.
            direction = np.exp(kap * (np.cos(delta) - 1.0)) / i0e(kap)
        if fa is not None and self.kind == ObsKind.RECALL:
            return np.asarray(
                fa + pd * direction * np.maximum(self.feature_lr - fa, 0.0), dtype=np.float64
            )
        gain = max(self.feature_lr / self.false_alarm_rate - 1.0, 0.0)
        return np.asarray(1.0 + pd * direction * gain, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class OfficerSweep:
    """An officer looked from each point of ``path`` (time, x, y, seconds), one look
    every few seconds, without finding the person. Unlike a witness report this is
    time-synchronous: a trajectory is only "in view" at a look if it was within
    ``radius_m`` of the officer at that moment (its position interpolated between
    filter steps). A look of ``s`` seconds in view misses with probability
    ``exp(-rate_per_s * s)`` (exponential detection, Koopman 1946)."""

    path: tuple[tuple[float, float, float, float], ...]
    radius_m: float = 40.0
    rate_per_s: float = 0.15
    place_id: int = -2

    @property
    def window(self) -> tuple[float, float]:
        return self.path[0][0], self.path[-1][0]

    def likelihood(self, pf: TrajectoryParticleFilter) -> F64:
        return self.likelihood_on(pf.hist_xy[: pf.k + 1], pf.hist_heading[: pf.k + 1], pf.dt)

    def flat(self, fa: F64 | None) -> F64 | None:
        return None

    def likelihood_on(
        self, hist_xy: F32, hist_heading: F32, dt: float, fa: F64 | None = None
    ) -> F64:
        seen_s = np.zeros(hist_xy.shape[1], dtype=np.float64)
        last = hist_xy.shape[0] - 1
        r2 = np.float32(self.radius_m**2)
        for t, x, y, secs in self.path:
            s = t / dt
            k = int(np.floor(s))
            if k > last:
                break
            f = np.float32(s - k) if k < last else np.float32(0.0)
            a = hist_xy[k]
            pos = a + (hist_xy[min(k + 1, last)] - a) * f
            d = pos - np.asarray((x, y), dtype=np.float32)
            seen_s += secs * (np.einsum("ij,ij->i", d, d) <= r2)
        return np.asarray(np.exp(-self.rate_per_s * seen_s), dtype=np.float64)


Report = NotSeen | Seen | OfficerSweep
