"""Trajectory particle filter over the street graph.

The posterior is a weighted set of *trajectories*, not just current positions: every
particle keeps its full path since the person was last seen. That makes delayed and
retrospective evidence exact — "our camera shows nobody between 3:00 and 3:30" or
"I saw him about ten minutes ago" re-weight whole paths, which then changes where the
person is *now*.

Weights are kept in log space. When the effective sample size falls below a threshold
the filter resamples (systematic resampling), copying histories along with state.

Resampling alone causes *path degeneracy*: after a few rounds all particles share a
handful of ancestral paths, so a later report about the past finds no particle that
went past that place and is silently lost. After every resampling the filter therefore
runs resample-move MCMC (Gilks & Berzuini, JRSS-B 2001): each particle proposes a new
path segment from a stored past state, simulated from the prior dynamics, and accepts
it with probability min(1, L(new)/L(old)) over every report that overlaps the
segment. Because the proposal is the prior, prior terms cancel and the move leaves the
posterior invariant. Static per-particle parameters (speed, stopping rate) are
refreshed with Liu & West (2001) kernel shrinkage, which preserves their mean and
variance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit

from searchlight.engine.exposure import exposure
from searchlight.engine.motion import MotionModel, ParticleState

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
LogLik = Callable[[F32, F32, float], F64]


@dataclass(frozen=True, slots=True)
class FilterConfig:
    n_particles: int = 8000
    dt_s: float = 15.0
    horizon_s: float = 4 * 3600.0
    resample_ess_frac: float = 0.5
    likelihood_floor: float = 1e-9
    # Resample-move (Gilks & Berzuini 2001): after each resampling, every particle
    # proposes to re-simulate its path from ``lag`` seconds ago under the prior
    # dynamics and accepts with an exact Metropolis-Hastings test on all evidence.
    rejuvenate: bool = True
    rejuvenation_lags_s: tuple[float, ...] = (600.0, 1200.0, 1800.0)
    snapshot_every: int = 20  # steps between stored particle states (move start points)
    # Liu & West (2001) shrinkage for static per-particle parameters (walking speed,
    # stopping rate) after resampling; discount factor delta.
    liu_west_delta: float = 0.98
    # Learn how often witnesses report someone else (observations.py): each particle
    # carries its own rate, prior logit-normal with this (median, sd on the logit
    # scale). None keeps the rate fixed, as before.
    false_alarm_prior: tuple[float, float] | None = None


class TrajectoryParticleFilter:
    """Bayesian estimate of where the person is, conditioned on every report so far.

    Time is measured in seconds since the person was last seen (t = 0).
    """

    def __init__(
        self,
        motion: MotionModel,
        start_xy: tuple[float, float],
        rng: np.random.Generator,
        config: FilterConfig | None = None,
        goal_nodes: list[int] | None = None,
    ) -> None:
        self.motion = motion
        self.cfg = config or FilterConfig()
        self.rng = rng
        n = self.cfg.n_particles
        self.state: ParticleState = motion.init_particles(start_xy, n, rng, goal_nodes)
        self.false_alarm: F64 | None = None
        if self.cfg.false_alarm_prior is not None:
            m, sd = self.cfg.false_alarm_prior
            self.false_alarm = expit(logit(m) + sd * rng.standard_normal(n))
        steps = int(np.ceil(self.cfg.horizon_s / self.cfg.dt_s)) + 1
        self.hist_xy: F32 = np.zeros((steps, n, 2), dtype=np.float32)
        self.hist_heading: F32 = np.zeros((steps, n), dtype=np.float32)
        self.k = 0
        self.logw: F64 = np.zeros(n)
        self.n_resamples = 0
        self.last_ess_frac = 1.0
        self.resampled = False
        self.snaps: dict[int, ParticleState] = {}
        self.moves_proposed = 0
        self.moves_accepted = 0
        self._record()

    # ------------------------------------------------------------------ time
    @property
    def dt(self) -> float:
        return self.cfg.dt_s

    @property
    def t(self) -> float:
        return self.k * self.cfg.dt_s

    @property
    def n(self) -> int:
        return self.state.size

    def step_of(self, t: float) -> int:
        return int(np.clip(round(t / self.dt), 0, self.k))

    def _record(self) -> None:
        self.hist_xy[self.k] = self.motion.positions(self.state)
        self.hist_heading[self.k] = self.motion.headings(self.state)
        if self.k % self.cfg.snapshot_every == 0:
            self.snaps[self.k] = self.state.copy()

    def advance_to(self, t: float) -> None:
        if t > self.cfg.horizon_s:
            raise ValueError(f"t={t:.0f}s beyond filter horizon {self.cfg.horizon_s:.0f}s")
        while self.t + self.dt <= t + 1e-9:
            self.motion.step(self.state, self.dt, self.rng)
            self.k += 1
            self._record()

    # ------------------------------------------------------------------ weights
    def weights(self) -> F64:
        w = np.exp(self.logw - self.logw.max())
        return np.asarray(w / w.sum(), dtype=np.float64)

    def ess(self) -> float:
        w = self.weights()
        return float(1.0 / np.sum(w * w))

    def update(self, likelihood: NDArray[np.floating]) -> float:
        """Multiply weights by a per-particle likelihood. Returns the evidence
        (marginal likelihood relative to the prior predictive), useful for checking
        how surprising a report was."""
        lik = np.maximum(np.asarray(likelihood, dtype=np.float64), self.cfg.likelihood_floor)
        prior = self.weights()
        evidence = float(np.dot(prior, lik))
        self.logw = self.logw + np.log(lik)
        self.logw -= self.logw.max()
        self.last_ess_frac = self.ess() / self.n  # before any resampling (diagnostic)
        self.resampled = self.last_ess_frac < self.cfg.resample_ess_frac
        if self.resampled:
            self.resample()
        return evidence

    def resample(self) -> None:
        w = self.weights()
        n = self.n
        positions = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(w), positions)
        idx = np.minimum(idx, n - 1)
        self.state = self.state.take(idx)
        self.hist_xy[: self.k + 1] = self.hist_xy[: self.k + 1][:, idx]
        self.hist_heading[: self.k + 1] = self.hist_heading[: self.k + 1][:, idx]
        self.snaps = {k: st.take(idx) for k, st in self.snaps.items()}
        if self.false_alarm is not None:
            self.false_alarm = self.false_alarm[idx]
        self.logw = np.zeros(n)
        self._liu_west()
        self.n_resamples += 1

    def _liu_west(self) -> None:
        """Liu & West (2001) shrinkage of static parameters in log space:
        theta' = a*theta + (1-a)*mean + N(0, h^2 var), a = (3d-1)/(2d), h^2 = 1-a^2.
        Applied to the live state only; the change takes effect from now on."""
        d = self.cfg.liu_west_delta
        a = (3 * d - 1) / (2 * d)
        h2 = 1.0 - a * a
        for name in ("speed", "settle_rate", "rest_mean", "kappa"):
            v = getattr(self.state, name)
            pos = v > 0
            if pos.sum() < 2:
                continue
            lv = np.log(v[pos])
            m, var = lv.mean(), lv.var()
            if lv.min() == lv.max():  # shared by everyone, not per person: nothing to refresh
                continue
            lv = a * lv + (1 - a) * m + np.sqrt(h2 * var) * self.rng.standard_normal(lv.size)
            v = v.copy()
            v[pos] = np.exp(lv)
            setattr(self.state, name, v)
        if self.false_alarm is not None:  # the same shrinkage on the logit scale
            lv = logit(self.false_alarm)
            m, var = lv.mean(), lv.var()
            lv = a * lv + (1 - a) * m + np.sqrt(h2 * var) * self.rng.standard_normal(lv.size)
            self.false_alarm = expit(lv)

    def rejuvenate(self, loglik_since: LogLik) -> None:
        """Resample-move MCMC over path segments (see module docstring).

        ``loglik_since(hist_xy, hist_heading, t_from)`` must return, per particle, the
        summed log-likelihood of every report whose window overlaps ``[t_from, now]``,
        evaluated on the given histories (shape ``(k+1, P, ...)``)."""
        if not self.cfg.rejuvenate:
            return
        for lag in self.cfg.rejuvenation_lags_s:
            k0 = max(k for k in self.snaps if k <= max(self.k - int(lag / self.dt), 0))
            if k0 >= self.k:
                continue
            self._move_from(k0, loglik_since)

    def _move_from(self, k0: int, loglik_since: LogLik) -> None:
        n, k = self.n, self.k
        rng = np.random.default_rng(self.rng.integers(2**63))
        st = self.snaps[k0].copy()
        seg_xy = np.empty((k - k0, n, 2), dtype=np.float32)
        seg_hd = np.empty((k - k0, n), dtype=np.float32)
        seg_snaps: dict[int, ParticleState] = {}
        for i, kk in enumerate(range(k0 + 1, k + 1)):
            self.motion.step(st, self.dt, rng)
            seg_xy[i] = self.motion.positions(st)
            seg_hd[i] = self.motion.headings(st)
            if kk % self.cfg.snapshot_every == 0:
                seg_snaps[kk] = st.copy()
        cand_xy = self.hist_xy[: k + 1].copy()
        cand_hd = self.hist_heading[: k + 1].copy()
        cand_xy[k0 + 1 :] = seg_xy
        cand_hd[k0 + 1 :] = seg_hd
        t0 = k0 * self.dt
        old = loglik_since(self.hist_xy[: k + 1], self.hist_heading[: k + 1], t0)
        new = loglik_since(cand_xy, cand_hd, t0)
        acc = np.log(rng.random(n)) < new - old
        self.moves_proposed += n
        self.moves_accepted += int(acc.sum())
        if not acc.any():
            return
        self.hist_xy[k0 + 1 : k + 1, acc] = seg_xy[:, acc]
        self.hist_heading[k0 + 1 : k + 1, acc] = seg_hd[:, acc]
        for name in (
            "edge",
            "offset",
            "speed",
            "rest_left",
            "stationary",
            "goal_node",
            "settle_rate",
            "rest_mean",
            "kappa",
        ):
            getattr(self.state, name)[acc] = getattr(st, name)[acc]
        for kk, snap in seg_snaps.items():
            if kk in self.snaps:
                for name in (
                    "edge",
                    "offset",
                    "speed",
                    "rest_left",
                    "stationary",
                    "goal_node",
                    "settle_rate",
                    "rest_mean",
                    "kappa",
                ):
                    getattr(self.snaps[kk], name)[acc] = getattr(snap, name)[acc]

    @property
    def acceptance_rate(self) -> float:
        return self.moves_accepted / max(self.moves_proposed, 1)

    # ------------------------------------------------------------------ evidence
    def past_exposure(
        self,
        places_xy: NDArray[np.floating],
        radius_m: NDArray[np.floating] | float,
        t_start: float,
        t_end: float,
    ) -> F32:
        """Seconds each particle spent near each place during ``[t_start, t_end]``."""
        a, b = self.step_of(max(t_start, 0.0)), self.step_of(min(t_end, self.t))
        if b < a:
            return np.zeros((np.asarray(places_xy).reshape(-1, 2).shape[0], self.n), np.float32)
        return exposure(self.hist_xy[a : b + 1], places_xy, radius_m, self.dt)

    def heading_at(self, t: float) -> F32:
        return np.asarray(self.hist_heading[self.step_of(t)], dtype=np.float32)

    def rollout(self, horizon_s: float, seed: int | None = None) -> F32:
        """Sample each particle's future path for ``horizon_s`` seconds without
        changing the filter. Returns ``(H, P, 2)`` positions."""
        rng = np.random.default_rng(seed if seed is not None else self.rng.integers(2**63))
        s = self.state.copy()
        h = int(np.ceil(horizon_s / self.dt))
        out = np.zeros((h, self.n, 2), dtype=np.float32)
        for i in range(h):
            self.motion.step(s, self.dt, rng)
            out[i] = self.motion.positions(s)
        return out

    # ------------------------------------------------------------------ summaries
    def positions(self) -> F64:
        return np.asarray(self.hist_xy[self.k], dtype=np.float64)

    def mass_within(self, xy: tuple[float, float], radius_m: float) -> float:
        d = self.positions() - np.asarray(xy)
        inside = np.einsum("ij,ij->i", d, d) <= radius_m**2
        return float(self.weights()[inside].sum())

    def mean(self) -> F64:
        return np.asarray(self.weights() @ self.positions(), dtype=np.float64)

    def credible_radius(self, mass: float = 0.5) -> float:
        """Radius around the weighted mean containing ``mass`` of the probability."""
        d = np.hypot(*(self.positions() - self.mean()).T)
        order = np.argsort(d)
        cum = np.cumsum(self.weights()[order])
        return float(d[order][min(np.searchsorted(cum, mass), len(d) - 1)])

    def heatmap(
        self, cell_m: float, bounds: tuple[float, float, float, float]
    ) -> tuple[F64, tuple[float, float, float, float]]:
        x0, y0, x1, y1 = bounds
        nx = max(int(np.ceil((x1 - x0) / cell_m)), 1)
        ny = max(int(np.ceil((y1 - y0) / cell_m)), 1)
        h, _, _ = np.histogram2d(
            self.positions()[:, 0],
            self.positions()[:, 1],
            bins=[nx, ny],
            range=[[x0, x0 + nx * cell_m], [y0, y0 + ny * cell_m]],
            weights=self.weights(),
        )
        return h, (x0, y0, x0 + nx * cell_m, y0 + ny * cell_m)

    def top_cluster(self, radius_m: float = 150.0, candidates: int = 400) -> tuple[F64, float]:
        """Point (among a sample of particle positions) whose ``radius_m`` circle holds
        the most probability, and that probability. Used to direct officers."""
        (xy, mass), *_ = self.top_clusters(1, radius_m, candidates=candidates)
        return xy, mass

    def top_clusters(
        self,
        k: int,
        radius_m: float = 150.0,
        min_sep_m: float = 300.0,
        candidates: int = 400,
        rng: np.random.Generator | None = None,
    ) -> list[tuple[F64, float]]:
        """Up to ``k`` well-separated high-probability circles, greedily: each pick
        removes the mass it covers before the next is chosen. Pass ``rng`` when only
        displaying them, so the filter's own random stream is left untouched."""
        pos = self.positions()
        w = self.weights().copy()
        n_c = min(candidates, int(np.count_nonzero(w)))
        pick = (rng or self.rng).choice(self.n, size=n_c, replace=False, p=w / w.sum())
        cand = pos[pick]
        inside = ((cand[:, None, :] - pos[None, :, :]) ** 2).sum(-1) <= radius_m**2
        out: list[tuple[F64, float]] = []
        alive = np.ones(n_c, dtype=bool)
        for _ in range(k):
            mass = np.where(alive, inside @ w, -1.0)
            j = int(np.argmax(mass))
            if mass[j] < 0:
                break
            out.append((cand[j], float(mass[j])))
            w = np.where(inside[j], 0.0, w)
            alive &= np.hypot(*(cand - cand[j]).T) >= min_sep_m
        return out
