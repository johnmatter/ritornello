"""Priority-Flood basin filling for lakes and oceans.

Implements Barnes (2014) Priority-Flood: a min-heap sweep inward from the
grid boundary, raising each cell to its spill elevation. Produces a filled
heightmap; the difference `filled - elevation` is the water depth.

Sea-level integration: the grid boundary is treated as the outflow to a sea
at `sea_level`. Boundary cells are pushed at `max(elev[boundary], sea_level)`,
so any cell whose drainage path passes through a sub-sea-level neighborhood
fills to at least `sea_level`. This unifies ocean flooding and inland pit
filling under one sweep. With `sea_level=None`, only inland pits fill.

The hot loop is JIT-compiled with numba over the same hand-rolled binary
heap used in `dijkstra.py` — numba doesn't support `heapq`.
"""

from __future__ import annotations

import numpy as np
from numba import njit


def priority_flood(
    elevation: np.ndarray,
    *,
    sea_level: float | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Priority-Flood on `elevation`.

    Returns `(water_depth, water)`:
        water_depth — float64 (W, H), ≥ 0. Positive in basins/oceans, 0 on dry land.
        water       — bool (W, H), True where `water_depth > 0`.

    `sea_level=None` runs pit-fill only (no ocean). Otherwise cells below
    `sea_level` flood as ocean and inland pits fill to their spill points.

    If `mask` is given, cells outside the mask are treated as outside the
    domain — they're excluded from the sweep and reported as dry (depth 0).
    """
    if elevation.ndim != 2:
        raise ValueError(f"elevation must be 2D, got shape {elevation.shape}")
    W, H = elevation.shape
    elev = np.ascontiguousarray(elevation, dtype=np.float64)

    # Sentinel: -inf means "no sea" — boundary pushes use max(elev, -inf) = elev.
    sl = -np.inf if sea_level is None else float(sea_level)

    if mask is None:
        mask_arr = np.ones((W, H), dtype=np.bool_)
        use_mask = False
    else:
        mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        use_mask = True

    filled = _priority_flood_jit(elev, sl, mask_arr, use_mask)
    water_depth = filled - elev
    # Floating-point noise can produce -0.0 or tiny negatives; clamp to 0.
    np.maximum(water_depth, 0.0, out=water_depth)
    if use_mask:
        water_depth = np.where(mask_arr, water_depth, 0.0)
    water = water_depth > 0.0
    return water_depth, water


@njit(cache=True)
def _priority_flood_jit(
    elev: np.ndarray,
    sea_level: float,
    mask: np.ndarray,
    use_mask: bool,
) -> np.ndarray:
    """Sweep min-heap from boundary inward; return `filled` heightmap.

    Each in-mask cell is pushed exactly once (we mark visited on push, not
    pop), so the heap size is bounded by W*H.
    """
    W, H = elev.shape
    filled = elev.copy()
    visited = np.zeros((W, H), dtype=np.bool_)

    max_heap = W * H + 1
    heap_d = np.empty(max_heap, dtype=np.float64)
    heap_x = np.empty(max_heap, dtype=np.int64)
    heap_y = np.empty(max_heap, dtype=np.int64)
    size = 0

    # Seed the heap with boundary cells. A boundary cell is one on the grid
    # edge OR (under a mask) adjacent to an out-of-mask cell — both drain to
    # the "outside," which we treat as a sea at `sea_level`.
    for x in range(W):
        for y in range(H):
            if use_mask and not mask[x, y]:
                continue
            is_boundary = (x == 0 or x == W - 1 or y == 0 or y == H - 1)
            if not is_boundary and use_mask:
                if (not mask[x - 1, y] or not mask[x + 1, y]
                        or not mask[x, y - 1] or not mask[x, y + 1]):
                    is_boundary = True
            if is_boundary:
                e = elev[x, y]
                if e < sea_level:
                    e = sea_level
                filled[x, y] = e
                visited[x, y] = True
                size = _heap_push(heap_d, heap_x, heap_y, size, e, x, y)

    while size > 0:
        h = heap_d[0]
        x = heap_x[0]
        y = heap_y[0]
        size = _heap_pop(heap_d, heap_x, heap_y, size)

        for k in range(4):
            if k == 0:
                nx = x + 1; ny = y
            elif k == 1:
                nx = x - 1; ny = y
            elif k == 2:
                nx = x; ny = y + 1
            else:
                nx = x; ny = y - 1
            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                continue
            if use_mask and not mask[nx, ny]:
                continue
            if visited[nx, ny]:
                continue
            visited[nx, ny] = True
            e = elev[nx, ny]
            if e < h:
                e = h
            filled[nx, ny] = e
            size = _heap_push(heap_d, heap_x, heap_y, size, e, nx, ny)

    return filled


@njit(cache=True)
def _heap_push(heap_d, heap_x, heap_y, size, d, x, y):
    """Sift-up push. Returns the new heap size."""
    heap_d[size] = d
    heap_x[size] = x
    heap_y[size] = y
    i = size
    while i > 0:
        parent = (i - 1) // 2
        if heap_d[i] < heap_d[parent]:
            tmp_d = heap_d[i]; heap_d[i] = heap_d[parent]; heap_d[parent] = tmp_d
            tmp_x = heap_x[i]; heap_x[i] = heap_x[parent]; heap_x[parent] = tmp_x
            tmp_y = heap_y[i]; heap_y[i] = heap_y[parent]; heap_y[parent] = tmp_y
            i = parent
        else:
            break
    return size + 1


@njit(cache=True)
def _heap_pop(heap_d, heap_x, heap_y, size):
    """Sift-down pop. Caller reads heap[0] *before* calling; returns new size."""
    new_size = size - 1
    if new_size > 0:
        heap_d[0] = heap_d[new_size]
        heap_x[0] = heap_x[new_size]
        heap_y[0] = heap_y[new_size]
        i = 0
        while True:
            left = 2 * i + 1
            right = 2 * i + 2
            smallest = i
            if left < new_size and heap_d[left] < heap_d[smallest]:
                smallest = left
            if right < new_size and heap_d[right] < heap_d[smallest]:
                smallest = right
            if smallest == i:
                break
            tmp_d = heap_d[i]; heap_d[i] = heap_d[smallest]; heap_d[smallest] = tmp_d
            tmp_x = heap_x[i]; heap_x[i] = heap_x[smallest]; heap_x[smallest] = tmp_x
            tmp_y = heap_y[i]; heap_y[i] = heap_y[smallest]; heap_y[smallest] = tmp_y
            i = smallest
    return new_size
