import numpy as np
import pytest

from ritornello import World


def test_dijkstra_single_point_manhattan():
    w = World(10, 10).dijkstra("d", goals=[(5, 5)])
    d = w.fields["d"]
    assert d[5, 5] == 0
    assert d[5, 6] == 1
    assert d[7, 5] == 2
    # 4-connected: Manhattan distance.
    assert d[0, 0] == 10
    assert d[9, 9] == 8


def test_dijkstra_multiple_goals_uses_nearest():
    w = World(10, 10).dijkstra("d", goals=[(0, 0), (9, 9)])
    d = w.fields["d"]
    assert d[0, 0] == 0
    assert d[9, 9] == 0
    # Cell at (5, 5) is equidistant-ish; closer to (0,0) by Manhattan: 10 vs 8 → wait
    # (5,5)→(0,0) = 10, (5,5)→(9,9) = 8. So d[5,5] should be 8.
    assert d[5, 5] == 8
    assert d[4, 4] == 8  # to (0,0) via Manhattan


def test_dijkstra_uniform_unit_cost_when_weights_none():
    w = World(5, 5).dijkstra("d", goals=[(0, 0)])
    assert w.fields["d"][4, 4] == 8


def test_dijkstra_with_weights_field():
    W, H = 5, 5
    w = (
        World(W, H)
        .field("cost", np.full((W, H), 2.0))
        .dijkstra("d", goals=[(0, 0)], weights="cost")
    )
    # Every step costs 2; (4,4) is 8 steps away → distance 16.
    assert w.fields["d"][4, 4] == 16


def test_dijkstra_inf_cost_blocks_propagation():
    W, H = 7, 1  # 1D corridor.
    cost = np.ones((W, H))
    cost[3, 0] = np.inf  # wall in the middle
    w = (
        World(W, H)
        .field("cost", cost)
        .dijkstra("d", goals=[(0, 0)], weights="cost")
    )
    d = w.fields["d"]
    assert d[2, 0] == 2
    assert np.isinf(d[3, 0])  # the wall itself
    assert np.isinf(d[4, 0])  # everything past the wall is unreachable
    assert np.isinf(d[6, 0])


def test_dijkstra_goals_as_field_name():
    W, H = 8, 8
    goal_field = np.zeros((W, H), dtype=bool)
    goal_field[2, 3] = True
    goal_field[5, 6] = True
    w = (
        World(W, H)
        .field("goals", goal_field)
        .dijkstra("d", goals="goals")
    )
    d = w.fields["d"]
    assert d[2, 3] == 0
    assert d[5, 6] == 0
    # (0,0) → nearest is (2,3) → 5
    assert d[0, 0] == 5


def test_dijkstra_goals_as_region_name():
    # The default world has a root region named "world" covering the whole domain.
    # Every cell is a goal → distance 0 everywhere.
    w = World(4, 4).dijkstra("d", goals="world")
    assert (w.fields["d"] == 0).all()


def test_dijkstra_goals_as_callable():
    w = World(6, 6).dijkstra("d", goals=lambda w: np.eye(6, dtype=bool))
    d = w.fields["d"]
    for i in range(6):
        assert d[i, i] == 0


def test_dijkstra_unknown_goal_name_raises():
    with pytest.raises(KeyError, match="no region or field"):
        World(4, 4).dijkstra("d", goals="nope")


def test_dijkstra_unknown_weight_field_raises():
    with pytest.raises(KeyError, match="weights field"):
        World(4, 4).dijkstra("d", goals=[(0, 0)], weights="missing")


def test_dijkstra_goal_outside_bounds_raises():
    with pytest.raises(ValueError, match="outside world bounds"):
        World(4, 4).dijkstra("d", goals=[(5, 0)])


def test_dijkstra_advances_spawn_counter():
    w0 = World(4, 4)
    w1 = w0.dijkstra("d", goals=[(0, 0)])
    assert w1.spawn_counter == w0.spawn_counter + 1


def test_dijkstra_maps_compose_as_arrays():
    """The composability property from the Brogue Dijkstra-maps article: two
    distance fields can be combined by ordinary array arithmetic to express
    tactical objectives like 'approach A while staying far from B'."""
    W, H = 11, 11
    w = (
        World(W, H)
        .dijkstra("d_treasure", goals=[(0, 0)])
        .dijkstra("d_threat", goals=[(10, 10)])
    )
    desirability = w.fields["d_threat"] - w.fields["d_treasure"]
    # Cell at the treasure is most desirable (high d_threat, zero d_treasure).
    best = np.unravel_index(np.argmax(desirability), desirability.shape)
    assert best == (0, 0)


# ---- Scoped dijkstra -------------------------------------------------------


def test_scoped_dijkstra_treats_outside_as_impassable():
    """Inside .where(mask), cells outside the mask are impassable (inf)."""
    scope = np.zeros((10, 10), dtype=bool)
    scope[:, :5] = True  # left half only
    w = World(10, 10).where(scope).dijkstra("d", goals=[(0, 0)])
    d = w.fields["d"]
    # Inside scope: ordinary manhattan distances.
    assert d[3, 4] == 7
    # Outside scope: unreachable.
    assert np.isinf(d[0, 5])
    assert np.isinf(d[9, 9])


def test_scoped_dijkstra_drops_goals_outside_scope():
    """Goals outside the scope mask are dropped from the source set."""
    scope = np.zeros((10, 10), dtype=bool)
    scope[:, :5] = True
    w = World(10, 10).where(scope).dijkstra("d", goals=[(0, 0), (9, 9)])
    d = w.fields["d"]
    # The in-scope goal is still a 0-distance source.
    assert d[0, 0] == 0
    # The out-of-scope goal is dropped, so its cell stays unreachable.
    assert np.isinf(d[9, 9])


def test_scoped_dijkstra_raises_when_no_goals_in_scope():
    scope = np.zeros((10, 10), dtype=bool)
    scope[:, :5] = True
    with pytest.raises(ValueError, match="scope"):
        World(10, 10).where(scope).dijkstra("d", goals=[(9, 9)])
