"""Time-in-view of particle trajectories at many places, computed with a spatial hash.

``exposure(X, places, radius, dt)[m, p]`` is how many seconds particle ``p`` spent
within ``radius[m]`` metres of place ``m`` over the trajectory slice ``X`` (shape
``(W, P, 2)``: W time steps, P particles). This is the quantity every detection
model needs (search theory's "time on target").

Brute force is ``W * P * M`` distance evaluations (e.g. 240 * 8000 * 300 = 576M).
Here each particle-step is hashed to a grid cell of side ``max(radius)``, each place is
registered in the 3x3 block of cells around it, and only colliding pairs get an exact
distance check — roughly ``W * P`` work regardless of how many places there are.

For a handful of places (every single-report likelihood) the hash costs more than it
saves, so each place gets a bounding-box prefilter on the stored float32 positions and
the exact float64 distance check only for the points inside the box. Both paths give
identical results.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_BIG = np.int64(1) << 31
_FEW_PLACES = 8
# Margin on the float32 box test. In UTM metres (|x| < 1.7e7) a float32 coordinate is
# within 0.5 m of its float64 value, so a 2 m margin never drops a point the exact
# check would keep.
_BOX_MARGIN_M = 2.0


def exposure(
    traj_xy: NDArray[np.floating],
    places_xy: NDArray[np.floating],
    radius_m: NDArray[np.floating] | float,
    dt: float,
) -> NDArray[np.float32]:
    places = np.asarray(places_xy, dtype=np.float64).reshape(-1, 2)
    m = places.shape[0]
    radius = np.broadcast_to(np.asarray(radius_m, dtype=np.float64), (m,))
    if m <= _FEW_PLACES:
        return _exposure_few(np.asarray(traj_xy), places, radius, dt)
    traj = np.asarray(traj_xy, dtype=np.float64)
    if traj.ndim == 2:
        traj = traj[None]
    w, p, _ = traj.shape
    out = np.zeros((m, p), dtype=np.float32)
    if m == 0 or w == 0 or p == 0:
        return out

    cell = float(max(radius.max(), 1.0))
    origin = np.minimum(traj.reshape(-1, 2).min(axis=0), places.min(axis=0)) - cell

    def keys(xy: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        c = np.floor((xy - origin) / cell).astype(np.int64)
        return c[:, 0], c[:, 1]

    # Register each place in the 3x3 neighbourhood of its cell.
    pcx, pcy = keys(places)
    dx, dy = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2))
    reg_key = ((pcx[:, None] + dx.ravel()) * _BIG + (pcy[:, None] + dy.ravel())).ravel()
    reg_place = np.repeat(np.arange(m), 9)
    order = np.argsort(reg_key, kind="stable")
    reg_key, reg_place = reg_key[order], reg_place[order]

    flat = traj.reshape(-1, 2)
    fcx, fcy = keys(flat)
    fkey = fcx * _BIG + fcy
    lo = np.searchsorted(reg_key, fkey, side="left")
    hi = np.searchsorted(reg_key, fkey, side="right")
    cnt = hi - lo
    hit = np.flatnonzero(cnt)
    if hit.size == 0:
        return out
    c = cnt[hit]
    step_idx = np.repeat(hit, c)
    starts = np.repeat(lo[hit], c)
    within = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
    place_idx = reg_place[starts + within]

    d = flat[step_idx] - places[place_idx]
    ok = np.einsum("ij,ij->i", d, d) <= radius[place_idx] ** 2
    particle_idx = step_idx[ok] % p
    flat_out = np.bincount(place_idx[ok] * p + particle_idx, minlength=m * p)
    out[:] = (flat_out.reshape(m, p) * dt).astype(np.float32)
    return out


def _exposure_few(
    traj: NDArray[np.floating],
    places: NDArray[np.float64],
    radius: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float32]:
    if traj.ndim == 2:
        traj = traj[None]
    w, p, _ = traj.shape
    out = np.zeros((places.shape[0], p), dtype=np.float32)
    if w == 0 or p == 0:
        return out
    x, y = traj[..., 0].ravel(), traj[..., 1].ravel()
    for j, ((px, py), r) in enumerate(zip(places, radius, strict=True)):
        pad = r + _BOX_MARGIN_M
        box = np.flatnonzero(
            (np.abs(x - x.dtype.type(px)) <= pad) & (np.abs(y - y.dtype.type(py)) <= pad)
        )
        if box.size == 0:
            continue
        dx = x[box].astype(np.float64) - px
        dy = y[box].astype(np.float64) - py
        ok = dx * dx + dy * dy <= r**2
        out[j] = (np.bincount(box[ok] % p, minlength=p) * dt).astype(np.float32)
    return out
