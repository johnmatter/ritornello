"""Multi-source Dijkstra distance fields and goal/cost resolution.

The workhorse field operation: textbook 4-connected binary-heap Dijkstra.
The hot loop is JIT-compiled with numba; numba doesn't support `heapq`, so
the heap is hand-rolled over three parallel arrays (distance + x + y).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from .world import World


Point = tuple[int, int]
GoalSpec = Iterable[Point] | str | Callable[["World"], np.ndarray]


def compute(world: "World", *, goals: GoalSpec, weights: str | None = None) -> np.ndarray:
    """Compute a 4-connected multi-source Dijkstra distance field on `world`.

    Returns a `(width, height)` float array of distances. Unreachable cells are `np.inf`.

    If `world` is scoped (via `.where(...)`), cells outside the scope mask are
    treated as impassable, and goal cells outside the scope are dropped from
    the source set (raising if none remain).
    """
    goal_mask = resolve_goal_mask(world, goals)
    cost = resolve_cost_field(world, weights)
    if world.mask is not None:
        goal_mask = goal_mask & world.mask
        if not goal_mask.any():
            raise ValueError("no goal cells fall inside the current scope mask")
        cost = np.where(world.mask, cost, np.inf)
    return _multi_source_dijkstra(goal_mask, cost)


def resolve_goal_mask(world: "World", goals: GoalSpec) -> np.ndarray:
    """Resolve a goal specification to a `(W, H)` boolean mask."""
    W, H = world.shape

    if callable(goals) and not isinstance(goals, str):
        mask = np.asarray(goals(world))
        if mask.shape != (W, H) or mask.dtype != bool:
            mask = mask.astype(bool)
            if mask.shape != (W, H):
                raise ValueError(
                    f"goal callable returned mask of shape {mask.shape}; expected {(W, H)}"
                )
        return mask

    if isinstance(goals, str):
        region = world.regions.find(goals)
        if region is not None:
            mask = np.zeros((W, H), dtype=bool)
            x0, y0, x1, y1 = region.bounds
            mask[x0:x1, y0:y1] = True
            return mask
        if goals in world.fields:
            return world.fields[goals].astype(bool)
        raise KeyError(
            f"goals={goals!r}: no region or field by that name "
            f"(regions={[r.name for r in world.regions.root.walk()]!r}, "
            f"fields={list(world.fields)!r})"
        )

    # Assume iterable of points.
    mask = np.zeros((W, H), dtype=bool)
    for pt in goals:
        x, y = pt
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"goal point {pt} is outside world bounds {(W, H)}")
        mask[x, y] = True
    if not mask.any():
        raise ValueError("no goal cells specified")
    return mask


def resolve_cost_field(world: "World", weights: str | None) -> np.ndarray:
    """Resolve a weights spec to a `(W, H)` per-cell traversal-cost array."""
    W, H = world.shape
    if weights is None:
        return np.ones((W, H), dtype=np.float64)
    if isinstance(weights, str):
        if weights not in world.fields:
            raise KeyError(f"weights field {weights!r} not found; have {list(world.fields)}")
        arr = world.fields[weights]
        if arr.shape != (W, H):
            raise ValueError(f"weights field {weights!r} has shape {arr.shape}; expected {(W, H)}")
        return arr.astype(np.float64, copy=False)
    raise TypeError(f"weights must be a field name (str) or None; got {type(weights).__name__}")


def _multi_source_dijkstra(goal_mask: np.ndarray, cost: np.ndarray) -> np.ndarray:
    gx, gy = np.nonzero(goal_mask)
    return _dijkstra_jit(
        np.ascontiguousarray(gx, dtype=np.int64),
        np.ascontiguousarray(gy, dtype=np.int64),
        np.ascontiguousarray(cost, dtype=np.float64),
    )


@njit(cache=True)
def _dijkstra_jit(
    goal_x: np.ndarray, goal_y: np.ndarray, cost: np.ndarray
) -> np.ndarray:
    """JIT 4-connected multi-source Dijkstra. Sources start at dist=0.

    Each cell is pushed onto the heap at most once per neighbor relaxation,
    so `4 * W * H + n_goals` is a strict upper bound on the heap size.
    """
    W, H = cost.shape
    dist = np.full((W, H), np.inf, dtype=np.float64)
    n_goals = goal_x.shape[0]
    max_heap = 4 * W * H + n_goals
    heap_d = np.empty(max_heap, dtype=np.float64)
    heap_x = np.empty(max_heap, dtype=np.int64)
    heap_y = np.empty(max_heap, dtype=np.int64)
    size = 0

    for k in range(n_goals):
        x = goal_x[k]
        y = goal_y[k]
        # Goal cells with infinite cost are still valid sources (they "exist").
        dist[x, y] = 0.0
        size = _heap_push(heap_d, heap_x, heap_y, size, 0.0, x, y)

    while size > 0:
        d = heap_d[0]
        x = heap_x[0]
        y = heap_y[0]
        size = _heap_pop(heap_d, heap_x, heap_y, size)
        if d > dist[x, y]:
            continue
        for k in range(4):
            if k == 0:
                nx = x + 1; ny = y
            elif k == 1:
                nx = x - 1; ny = y
            elif k == 2:
                nx = x; ny = y + 1
            else:
                nx = x; ny = y - 1
            if 0 <= nx < W and 0 <= ny < H:
                step = cost[nx, ny]
                if not np.isfinite(step):
                    continue
                nd = d + step
                if nd < dist[nx, ny]:
                    dist[nx, ny] = nd
                    size = _heap_push(heap_d, heap_x, heap_y, size, nd, nx, ny)

    return dist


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
    """Sift-down pop. Caller is responsible for reading heap[0] *before* calling
    this; returns the new heap size."""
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
