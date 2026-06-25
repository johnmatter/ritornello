#!/usr/bin/env python
"""Reproducible benchmark for the numba-JIT speedup of hydraulic erosion.

`ritornello`'s erosion droplet loop ships compiled with `@njit` (see
`src/ritornello/erosion.py`). This script proves the speedup claim by timing
`hydraulic_erode` on a fixed elevation field, fixed seed, and fixed droplet
count under two regimes:

  1. **JIT**  — the kernels as they ship, compiled by numba.
  2. **Pure** — the identical kernels with numba disabled.

The catch (and why this isn't a one-liner): a compiled kernel binds the
*dispatcher* of every kernel it calls at compile time. `hydraulic_erode` fans
out across four mutually-calling `@njit` kernels (`_simulate_all` →
`_simulate_droplet` → `_bilinear_deposit` / `_bilinear_erode`), so swapping a
single top-level global to `.py_func` would leave the inner calls jitted and
report a bogus ratio. We sidestep that entirely with `NUMBA_DISABLE_JIT=1`,
which numba honors at import time and applies to *all* kernels uniformly. Since
the flag must be set before numba imports, the pure leg runs in a subprocess
with that variable in its environment.

Usage:

    python benchmarks/erosion_bench.py          # run both legs, print the ratio
    python benchmarks/erosion_bench.py --pure    # time the pure-Python leg only
                                                 # (intended to be invoked with
                                                 #  NUMBA_DISABLE_JIT=1 in env)

Determinism: the elevation field and droplet stream derive solely from SEED,
so the workload is bit-identical across machines and runs (respecting the
repo's bit-determinism invariant). Timings vary; the ratio is the durable
number.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Fixed workload — hot enough to be representative, quick enough for CI.
GRID = 256          # elevation field is GRID × GRID
N_DROPLETS = 10_000  # droplets simulated per timed run
SEED = 20260624     # fixes both the terrain and the droplet RNG stream
REPEATS = 3         # timed runs per leg; we keep the best (min) to cut noise

# The package lives under ../src relative to this file; make it importable when
# the script is run from a clean checkout without an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))


def make_elevation() -> np.ndarray:
    """Build the fixed terrain the droplets erode.

    Uses the library's own `noise.fbm`, so the field is exactly what ships and
    is bit-identical given SEED. Generation is *not* timed; it is numba-free and
    identical in both legs."""
    from ritornello import World, noise

    world = World(GRID, GRID, seed=SEED).field(
        "elevation", noise.fbm(octaves=5, scale=40.0)
    )
    return np.ascontiguousarray(world.fields["elevation"], dtype=np.float64)


def time_erode(elevation: np.ndarray) -> float:
    """Return the best-of-REPEATS wall time (seconds) for one erosion run.

    A warm-up call precedes the timed runs so numba's compile time is excluded
    from the JIT measurement (it is a cheap no-op when numba is disabled)."""
    from ritornello.erosion import hydraulic_erode

    # Warm-up: triggers JIT compilation (no-op under NUMBA_DISABLE_JIT).
    warm_rng = np.random.default_rng(SEED)
    hydraulic_erode(elevation.copy(), n_droplets=N_DROPLETS, rng=warm_rng)

    best = float("inf")
    for _ in range(REPEATS):
        rng = np.random.default_rng(SEED)
        work = elevation.copy()
        start = time.perf_counter()
        hydraulic_erode(work, n_droplets=N_DROPLETS, rng=rng)
        best = min(best, time.perf_counter() - start)
    return best


def _jit_is_disabled() -> bool:
    """True when numba is running with JIT disabled in this process."""
    from numba import config

    return bool(config.DISABLE_JIT)


def run_pure_leg() -> float:
    """Time the pure-Python leg and emit a machine-parseable line on stdout.

    Invoked as `python erosion_bench.py --pure` inside a subprocess whose env
    carries NUMBA_DISABLE_JIT=1."""
    if not _jit_is_disabled():
        print(
            "warning: --pure invoked without NUMBA_DISABLE_JIT=1; "
            "kernels are still JIT-compiled and the baseline will be wrong.",
            file=sys.stderr,
        )
    elapsed_ms = time_erode(make_elevation()) * 1000.0
    print(f"PURE_MS={elapsed_ms:.4f}")
    return elapsed_ms


def run_both_legs() -> tuple[float, float, float]:
    """Time the JIT leg in-process and the pure leg in a subprocess.

    Returns `(pure_ms, jit_ms, ratio)`."""
    if _jit_is_disabled():
        sys.exit(
            "error: NUMBA_DISABLE_JIT is set in this environment, so the JIT "
            "leg would not be compiled. Unset it and re-run."
        )

    jit_ms = time_erode(make_elevation()) * 1000.0

    env = dict(os.environ, NUMBA_DISABLE_JIT="1")
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--pure"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"PURE_MS=([0-9.]+)", proc.stdout)
    if match is None:
        sys.exit(f"error: could not parse pure-leg output:\n{proc.stdout}\n{proc.stderr}")
    pure_ms = float(match.group(1))

    ratio = pure_ms / jit_ms
    return pure_ms, jit_ms, ratio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pure",
        action="store_true",
        help="time the pure-Python leg only (run with NUMBA_DISABLE_JIT=1)",
    )
    args = parser.parse_args()

    if args.pure:
        run_pure_leg()
        return

    pure_ms, jit_ms, ratio = run_both_legs()
    print(
        f"grid {GRID}×{GRID}, {N_DROPLETS:,} droplets, seed {SEED}, "
        f"best of {REPEATS}"
    )
    print(f"JIT speedup: {ratio:.1f}× (pure {pure_ms:.1f} ms → jit {jit_ms:.1f} ms)")


if __name__ == "__main__":
    main()
