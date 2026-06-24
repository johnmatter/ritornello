"""Noise generators. Each returns a callable `(world) -> ndarray` of shape (W, H)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from opensimplex import OpenSimplex


FieldGenerator = Callable[["World"], np.ndarray]  # noqa: F821 (forward ref)


def const(value: float) -> FieldGenerator:
    """A field filled with a single constant value."""
    def sampler(world):
        return np.full(world.shape, value, dtype=np.float64)
    return sampler


def fbm(
    octaves: int = 6,
    scale: float = 120.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    *,
    seed_offset: int = 0,
) -> FieldGenerator:
    """Fractional Brownian Motion built from layered OpenSimplex octaves.

    Output is normalized to roughly [-1, 1]. Each call samples a per-op RNG
    substream via `world._spawn()`, so the same seed and chain position give
    bit-identical output.
    """
    def sampler(world):
        rng, _ = world._spawn()
        base_seed = int(rng.integers(0, 2**31 - 1)) + seed_offset
        W, H = world.shape
        result = np.zeros((W, H), dtype=np.float64)
        amp = 1.0
        freq = 1.0
        amp_sum = 0.0
        for octave in range(octaves):
            gen = OpenSimplex(seed=base_seed + octave)
            xs = (np.arange(W) * freq / scale).astype(np.float64)
            ys = (np.arange(H) * freq / scale).astype(np.float64)
            # noise2array(x, y) returns shape (len(y), len(x)); transpose to (W, H).
            octave_arr = gen.noise2array(xs, ys).T
            result += amp * octave_arr
            amp_sum += amp
            amp *= persistence
            freq *= lacunarity
        return result / amp_sum
    return sampler
