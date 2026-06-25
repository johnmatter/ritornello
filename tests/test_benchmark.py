"""Opt-in regression guard for the erosion JIT speedup.

This is deselected from the default suite (`-m "not benchmark"` in
pyproject.toml) because it shells out and runs the multi-second pure-Python
leg. Run it explicitly with:

    uv run pytest -m benchmark

It asserts only a loose floor (>20×) so it flags a regression — e.g. the JIT
silently falling back to the interpreter — without being flaky on slow CI.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_BENCH = Path(__file__).resolve().parent.parent / "benchmarks" / "erosion_bench.py"


@pytest.mark.benchmark
def test_erosion_jit_speedup_clears_floor():
    proc = subprocess.run(
        [sys.executable, str(_BENCH)],
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"([0-9.]+)×", proc.stdout)
    assert match is not None, f"no ratio in benchmark output:\n{proc.stdout}\n{proc.stderr}"
    ratio = float(match.group(1))
    assert ratio > 20.0, f"erosion JIT speedup regressed to {ratio:.1f}× (expected >20×)"
