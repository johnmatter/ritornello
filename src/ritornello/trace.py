"""Gradient-descent path tracing on a scalar field.

Pairs with `.dijkstra(...)`: dijkstra builds a distance-to-goal field, then
`.trace(source=, field=)` walks 4-connected downhill from each source to a
goal cell, painting the path into a boolean layer. The classic use is rivers
(dijkstra from sea with elevation-weighted cost, trace from each spring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from .world import World


Point = tuple[int, int]
SourceSpec = Point | Iterable[Point]


_OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def trace_paths(field: np.ndarray, sources: list[Point]) -> np.ndarray:
    """Trace 4-connected gradient-descent paths on `field` from each source.
    Returns a boolean mask of cells visited by any path."""
    W, H = field.shape
    visited = np.zeros((W, H), dtype=bool)
    for sx, sy in sources:
        _trace_one(field, sx, sy, visited)
    return visited


def _trace_one(field: np.ndarray, x: int, y: int, visited: np.ndarray) -> None:
    W, H = field.shape
    visited[x, y] = True
    while field[x, y] > 0:
        best_v = field[x, y]
        best: Point | None = None
        for dx, dy in _OFFSETS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                v = field[nx, ny]
                if v < best_v:
                    best_v = v
                    best = (nx, ny)
        if best is None:
            return  # local minimum or plateau; stop
        x, y = best
        visited[x, y] = True


def resolve_sources(world: "World", source) -> list[Point]:
    """Resolve a source spec to a list of `(x, y)` points.

    Accepts a single `(x, y)` tuple or an iterable of such tuples.
    """
    W, H = world.shape
    if (
        isinstance(source, tuple)
        and len(source) == 2
        and all(isinstance(c, (int, np.integer)) for c in source)
    ):
        pts: list[Point] = [(int(source[0]), int(source[1]))]
    else:
        try:
            pts = [(int(x), int(y)) for x, y in source]
        except (TypeError, ValueError) as e:
            raise TypeError(
                f"source must be a point (x, y) or iterable of points; got {source!r}"
            ) from e
    if not pts:
        raise ValueError("no source points specified")
    for x, y in pts:
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"source point ({x}, {y}) is outside world bounds {(W, H)}")
    return pts
