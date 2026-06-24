"""Point placement (`.scatter`).

Layers are boolean fields: cells where a point lives are True. `.scatter` is
additive — running it twice on the same layer accumulates points.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .regions import Region
    from .world import World


def scatter_into(layer: np.ndarray, valid: np.ndarray, n: int, rng: np.random.Generator) -> None:
    """Pick `n` random cells where `valid` is True and `layer` is currently False,
    and set them True in `layer`. Mutates `layer` in place."""
    available = valid & ~layer
    idxs = np.flatnonzero(available)
    if n > idxs.size:
        raise ValueError(
            f"scatter: requested {n} points but only {idxs.size} valid empty cells are available"
        )
    chosen = rng.choice(idxs, size=n, replace=False)
    flat = layer.reshape(-1)
    flat[chosen] = True


def bounds_to_mask(shape: tuple[int, int], bounds: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    x0, y0, x1, y1 = bounds
    mask[x0:x1, y0:y1] = True
    return mask


def region_mask(region: "Region", world_shape: tuple[int, int]) -> np.ndarray:
    if region.mask is not None:
        return region.mask
    return bounds_to_mask(world_shape, region.bounds)


def get_or_init_layer(world: "World", name: str) -> np.ndarray:
    if name in world.fields:
        existing = world.fields[name]
        if existing.dtype != bool:
            raise TypeError(
                f"scatter layer {name!r} exists as dtype {existing.dtype}; expected bool"
            )
        return np.array(existing, copy=True)
    return np.zeros(world.shape, dtype=bool)


def resolve_predicate(world: "World", where) -> np.ndarray:
    if where is None:
        return np.ones(world.shape, dtype=bool)
    if isinstance(where, np.ndarray):
        arr = where
    elif callable(where):
        arr = where(world)
    else:
        raise TypeError(f"scatter where= must be ndarray, callable, or None; got {type(where).__name__}")
    arr = np.asarray(arr)
    if arr.shape != world.shape:
        raise ValueError(f"scatter where= mask shape {arr.shape} != world shape {world.shape}")
    return arr.astype(bool, copy=False)
