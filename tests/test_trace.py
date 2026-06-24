"""Tests for `.trace(source=, field=)` gradient-descent path tracing."""

import numpy as np
import pytest

from ritornello import World


def _linear_x_gradient(W: int, H: int) -> np.ndarray:
    """field[x, y] = x — goal at x=0, monotonic increase to the right."""
    return np.tile(np.arange(W, dtype=float).reshape(W, 1), (1, H))


def test_trace_single_path_on_linear_gradient():
    """On a horizontal gradient, trace walks straight from high x to x=0."""
    W, H = 10, 4
    w = (
        World(W, H)
        ._with_field("dist", _linear_x_gradient(W, H))
        .trace("path", source=(9, 2), field="dist")
    )
    path = w.fields["path"]
    # Walked the full row y=2 from x=9 down to x=0.
    assert path[:, 2].all()
    assert path[:, 2].sum() == 10
    # Other rows untouched.
    assert path[:, 0].sum() == 0
    assert path[:, 1].sum() == 0
    assert path[:, 3].sum() == 0


def test_trace_stops_at_zero():
    """Trace stops the moment it lands on a value-0 cell (dijkstra goal)."""
    field = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    w = (
        World(5, 1)
        ._with_field("d", field)
        .trace("p", source=(4, 0), field="d")
    )
    assert w.fields["p"].sum() == 5
    assert w.fields["p"][0, 0]


def test_trace_with_dijkstra_reaches_goal():
    """End-to-end: dijkstra builds a distance field, trace lands on the goal."""
    w = (
        World(20, 20, seed=1)
        .dijkstra("d", goals=[(0, 0)])
        .trace("p", source=(15, 10), field="d")
    )
    p = w.fields["p"]
    assert p[0, 0]
    assert p[15, 10]


def test_trace_multiple_sources_accumulate_in_one_call():
    """Passing a list of sources ORs their paths into the layer."""
    W, H = 12, 12
    w = (
        World(W, H)
        ._with_field("d", _linear_x_gradient(W, H))
        .trace("p", source=[(11, 3), (11, 7)], field="d")
    )
    p = w.fields["p"]
    assert p[:, 3].sum() == 12
    assert p[:, 7].sum() == 12
    assert p.sum() == 24


def test_trace_is_additive_across_calls():
    """A second .trace() into the same layer ORs with the first."""
    W, H = 8, 8
    w = (
        World(W, H)
        ._with_field("d", _linear_x_gradient(W, H))
        .trace("p", source=(7, 1), field="d")
        .trace("p", source=(7, 5), field="d")
    )
    p = w.fields["p"]
    assert p[:, 1].sum() == 8
    assert p[:, 5].sum() == 8
    assert p.sum() == 16


def test_trace_unknown_field_raises():
    w = World(4, 4)
    with pytest.raises(KeyError, match="not found"):
        w.trace("p", source=(0, 0), field="missing")


def test_trace_unreachable_source_raises():
    """A source on an inf cell raises — no descent is possible."""
    field = np.full((4, 4), np.inf)
    field[0, 0] = 0.0
    w = World(4, 4)._with_field("d", field)
    with pytest.raises(ValueError, match="unreachable"):
        w.trace("p", source=(2, 2), field="d")


def test_trace_out_of_bounds_source_raises():
    w = World(5, 5)._with_field("d", np.zeros((5, 5)))
    with pytest.raises(ValueError, match="outside world bounds"):
        w.trace("p", source=(99, 0), field="d")


def test_trace_field_must_be_numeric():
    """Bool / object fields are rejected — trace needs ordered values."""
    w = World(4, 4).field("terrain", lambda _: np.zeros((4, 4), dtype=object))
    with pytest.raises(TypeError, match="numeric"):
        w.trace("p", source=(0, 0), field="terrain")


def test_trace_advances_spawn_counter():
    """Non-stochastic but still bumps the counter so insertion doesn't
    reshuffle downstream RNG substreams (mirrors .dijkstra / .field)."""
    w0 = World(8, 8)._with_field("d", np.zeros((8, 8)))
    w1 = w0.trace("p", source=(0, 0), field="d")
    assert w1.spawn_counter == w0.spawn_counter + 1


def test_trace_is_deterministic_with_dijkstra():
    """Same seed + chain → identical river path."""
    a = (
        World(30, 30, seed=11)
        .field("h", lambda w: np.fromfunction(lambda x, y: (x + y).astype(float), w.shape))
        .dijkstra("d", goals=[(0, 0)], weights="h")
        .trace("p", source=(29, 29), field="d")
    )
    b = (
        World(30, 30, seed=11)
        .field("h", lambda w: np.fromfunction(lambda x, y: (x + y).astype(float), w.shape))
        .dijkstra("d", goals=[(0, 0)], weights="h")
        .trace("p", source=(29, 29), field="d")
    )
    assert np.array_equal(a.fields["p"], b.fields["p"])
