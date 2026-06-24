"""Hydraulic erosion via Beyer-style particle simulation.

Each droplet spawns at a random cell, then descends the height field by
inertial gradient following: at every step we bilinearly interpolate the
slope, accumulate speed from `gravity * dh`, and either erode (when carrying
less than capacity allows) or deposit (when carrying more, or going uphill).
Output is a triple `(eroded_elevation, flow_accumulation, sediment_thickness)`
where sediment is the net per-cell `(deposits - erosions)` for the run.

The droplet loop is JIT-compiled with numba (`@njit`). All randomness is
sampled in Python before the loop and passed in as arrays, keeping the JIT
function pure-numeric and preserving bit-exact determinism across runs with
the same seed. Parallelism via `prange` would race on the shared elevation/
flow arrays, so the loop is sequential — fast enough at ~30k droplets/sec
on an M-series Mac.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Physics constants. TODO(jmm): expose as kwargs if users need to tune.
_INERTIA = 0.05         # 0 = water always follows steepest descent, 1 = momentum only
_CAPACITY = 4.0         # sediment-per-(slope*speed*water) the droplet can carry
_DEPOSIT_RATE = 0.3     # fraction of excess sediment dropped per step
_EROSION_RATE = 0.3     # fraction of capacity headroom carved out per step
_EVAPORATION = 0.01     # fraction of water lost per step
_GRAVITY = 4.0          # accelerates speed by sqrt(gravity * dh) on descent
_MIN_SLOPE = 0.01       # floor for capacity calc — keeps flats from going zero-capacity
_MAX_STEPS = 64         # droplets die after this many cells walked
_WATER_EPS = 0.01       # droplet dies when water falls below this


def hydraulic_erode(
    elevation: np.ndarray,
    *,
    n_droplets: int,
    rng: np.random.Generator,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate `n_droplets` particles descending `elevation`.

    Returns `(eroded, flow, sediment)` — all float64, same shape as `elevation`.
    `eroded` is the mutated height. `flow` counts droplet-cell visits.
    `sediment` is the net `(deposit - erode)` per cell; equals `eroded - input`.

    If `mask` is given, droplets only spawn in masked cells and die immediately
    on stepping into an unmasked cell (mask edge behaves like map edge).
    """
    if elevation.ndim != 2:
        raise ValueError(f"elevation must be 2D, got shape {elevation.shape}")
    W, H = elevation.shape
    eroded = elevation.astype(np.float64, copy=True)
    flow = np.zeros((W, H), dtype=np.float64)

    # Eligible spawn cells: must have all four corners of the 2×2 sampling
    # neighborhood inside the grid (and inside the mask if present).
    spawn_ok = np.zeros((W, H), dtype=bool)
    spawn_ok[: W - 1, : H - 1] = True
    if mask is not None:
        spawn_ok &= mask
    idxs = np.flatnonzero(spawn_ok)
    if idxs.size == 0:
        # No legal spawn cells — return inputs unchanged.
        return eroded, flow, np.zeros((W, H), dtype=np.float64)

    chosen = rng.choice(idxs, size=n_droplets, replace=True)
    spawn_x, spawn_y = np.unravel_index(chosen, (W, H))
    jitter = rng.uniform(0.0, 1.0, size=(n_droplets, 2))

    # numba needs a concrete mask array; pass an all-True sentinel when absent.
    if mask is None:
        mask_arr = np.ones((W, H), dtype=np.bool_)
        use_mask = False
    else:
        mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        use_mask = True

    _simulate_all(
        eroded, flow,
        np.ascontiguousarray(spawn_x, dtype=np.int64),
        np.ascontiguousarray(spawn_y, dtype=np.int64),
        np.ascontiguousarray(jitter[:, 0], dtype=np.float64),
        np.ascontiguousarray(jitter[:, 1], dtype=np.float64),
        mask_arr, use_mask,
    )

    sediment = eroded - elevation.astype(np.float64, copy=False)
    return eroded, flow, sediment


@njit(cache=True, fastmath=True)
def _simulate_all(
    elev: np.ndarray,
    flow: np.ndarray,
    spawn_x: np.ndarray,
    spawn_y: np.ndarray,
    jitter_x: np.ndarray,
    jitter_y: np.ndarray,
    mask: np.ndarray,
    use_mask: bool,
) -> None:
    """Drive every droplet sequentially. Order matters for determinism, so this
    is single-threaded — `prange` here would race on `elev` and `flow` writes."""
    n = spawn_x.shape[0]
    for i in range(n):
        _simulate_droplet(
            elev, flow,
            float(spawn_x[i]) + jitter_x[i],
            float(spawn_y[i]) + jitter_y[i],
            mask, use_mask,
        )


@njit(cache=True, fastmath=True)
def _simulate_droplet(
    elev: np.ndarray,
    flow: np.ndarray,
    px: float,
    py: float,
    mask: np.ndarray,
    use_mask: bool,
) -> None:
    """Walk one droplet to death, mutating `elev` and `flow` in place."""
    W, H = elev.shape
    vx = 0.0
    vy = 0.0
    water = 1.0
    sediment = 0.0

    for _step in range(_MAX_STEPS):
        cx = int(px)
        cy = int(py)
        if cx < 0 or cy < 0 or cx >= W - 1 or cy >= H - 1:
            return
        if use_mask and not mask[cx, cy]:
            return

        fx = px - cx
        fy = py - cy

        h00 = elev[cx, cy]
        h10 = elev[cx + 1, cy]
        h01 = elev[cx, cy + 1]
        h11 = elev[cx + 1, cy + 1]
        h_old = (
            h00 * (1.0 - fx) * (1.0 - fy)
            + h10 * fx * (1.0 - fy)
            + h01 * (1.0 - fx) * fy
            + h11 * fx * fy
        )
        gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
        gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx

        vx = vx * _INERTIA - gx * (1.0 - _INERTIA)
        vy = vy * _INERTIA - gy * (1.0 - _INERTIA)
        speed_dir = (vx * vx + vy * vy) ** 0.5
        if speed_dir < 1e-9:
            _bilinear_deposit(elev, cx, cy, fx, fy, sediment)
            return
        vx /= speed_dir
        vy /= speed_dir

        new_px = px + vx
        new_py = py + vy
        new_cx = int(new_px)
        new_cy = int(new_py)
        if new_cx < 0 or new_cy < 0 or new_cx >= W - 1 or new_cy >= H - 1:
            _bilinear_deposit(elev, cx, cy, fx, fy, sediment)
            return
        if use_mask and not mask[new_cx, new_cy]:
            _bilinear_deposit(elev, cx, cy, fx, fy, sediment)
            return

        flow[new_cx, new_cy] += 1.0

        new_fx = new_px - new_cx
        new_fy = new_py - new_cy
        h_new = (
            elev[new_cx, new_cy] * (1.0 - new_fx) * (1.0 - new_fy)
            + elev[new_cx + 1, new_cy] * new_fx * (1.0 - new_fy)
            + elev[new_cx, new_cy + 1] * (1.0 - new_fx) * new_fy
            + elev[new_cx + 1, new_cy + 1] * new_fx * new_fy
        )
        dh = h_new - h_old

        speed_sq = -dh * _GRAVITY
        speed = speed_sq ** 0.5 if speed_sq > 0.0 else 0.0

        slope_for_cap = -dh if -dh > _MIN_SLOPE else _MIN_SLOPE
        capacity = slope_for_cap * speed * water * _CAPACITY

        if sediment > capacity or dh > 0.0:
            if dh > 0.0:
                deposit = dh if dh < sediment else sediment
            else:
                deposit = (sediment - capacity) * _DEPOSIT_RATE
            _bilinear_deposit(elev, cx, cy, fx, fy, deposit)
            sediment -= deposit
        else:
            erode_amt = (capacity - sediment) * _EROSION_RATE
            if erode_amt > -dh:
                erode_amt = -dh
            _bilinear_erode(elev, cx, cy, fx, fy, erode_amt)
            sediment += erode_amt

        water *= 1.0 - _EVAPORATION
        if water < _WATER_EPS:
            _bilinear_deposit(elev, new_cx, new_cy, new_fx, new_fy, sediment)
            return

        px = new_px
        py = new_py

    cx = int(px)
    cy = int(py)
    if 0 <= cx < W - 1 and 0 <= cy < H - 1:
        _bilinear_deposit(elev, cx, cy, px - cx, py - cy, sediment)


@njit(cache=True, fastmath=True)
def _bilinear_deposit(
    elev: np.ndarray, cx: int, cy: int, fx: float, fy: float, amount: float
) -> None:
    if amount == 0.0:
        return
    elev[cx, cy]         += amount * (1.0 - fx) * (1.0 - fy)
    elev[cx + 1, cy]     += amount * fx * (1.0 - fy)
    elev[cx, cy + 1]     += amount * (1.0 - fx) * fy
    elev[cx + 1, cy + 1] += amount * fx * fy


@njit(cache=True, fastmath=True)
def _bilinear_erode(
    elev: np.ndarray, cx: int, cy: int, fx: float, fy: float, amount: float
) -> None:
    if amount <= 0.0:
        return
    elev[cx, cy]         -= amount * (1.0 - fx) * (1.0 - fy)
    elev[cx + 1, cy]     -= amount * fx * (1.0 - fy)
    elev[cx, cy + 1]     -= amount * (1.0 - fx) * fy
    elev[cx + 1, cy + 1] -= amount * fx * fy
