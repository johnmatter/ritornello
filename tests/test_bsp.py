import numpy as np
import pytest

from ritornello import World


def test_bsp_produces_leaves_at_least_min_size():
    min_size = 8
    w = World(80, 50, seed=1).bsp(min_size=min_size)
    leaves = w.regions.leaves()
    assert len(leaves) > 1
    for r in leaves:
        assert r.width >= min_size
        assert r.height >= min_size


def test_bsp_leaves_tile_the_domain():
    w = World(64, 48, seed=2).bsp(min_size=8)
    coverage = np.zeros((64, 48), dtype=int)
    for r in w.regions.leaves():
        x0, y0, x1, y1 = r.bounds
        coverage[x0:x1, y0:y1] += 1
    # Every cell covered by exactly one leaf.
    assert (coverage == 1).all()


def test_bsp_deterministic_under_seed():
    a = World(80, 50, seed=7).bsp(min_size=8)
    b = World(80, 50, seed=7).bsp(min_size=8)
    assert [r.bounds for r in a.regions.leaves()] == [r.bounds for r in b.regions.leaves()]


def test_bsp_advances_spawn_counter():
    w0 = World(40, 40)
    w1 = w0.bsp(min_size=8)
    assert w1.spawn_counter == w0.spawn_counter + 1


def test_rooms_carves_floor_inside_leaves():
    w = (
        World(40, 40, seed=3)
        .fill("wall")
        .bsp(min_size=8)
        .rooms()
    )
    arr = w.fields["terrain"]
    # At least one floor cell exists per leaf.
    for r in w.regions.leaves():
        room = r.metadata.get("room")
        assert room is not None, "leaf is missing room metadata"
        rx0, ry0, rx1, ry1 = room
        assert (arr[rx0:rx1, ry0:ry1] == "floor").all()
        # Room sits inside the leaf bounds.
        x0, y0, x1, y1 = r.bounds
        assert x0 <= rx0 and rx1 <= x1
        assert y0 <= ry0 and ry1 <= y1


def test_rooms_creates_field_when_absent():
    w = World(40, 40, seed=3).bsp(min_size=8).rooms()
    assert "terrain" in w.fields
    # Cells outside any room remain 'wall' (the default initialization).
    assert (w.fields["terrain"] == "wall").any()
    assert (w.fields["terrain"] == "floor").any()


def test_connect_requires_rooms_first():
    with pytest.raises(KeyError, match="connect"):
        World(40, 40).bsp(min_size=8).connect()


def test_connect_makes_all_rooms_reachable():
    """The v0 dungeon correctness invariant: after fill/bsp/rooms/connect, all rooms
    are mutually reachable as floor cells via 4-connected adjacency."""
    w = (
        World(60, 40, seed=11)
        .fill("wall")
        .bsp(min_size=8)
        .rooms()
        .connect()
    )
    # Build a cost field from terrain and Dijkstra-flood from one room.
    terrain = w.fields["terrain"]
    cost = np.where(terrain == "floor", 1.0, np.inf)
    first_room = w.regions.leaves()[0].metadata["room"]
    rx0, ry0, _, _ = first_room
    w2 = (
        w.field("_cost", cost)
        .dijkstra("_d", goals=[(rx0, ry0)], weights="_cost")
    )
    dist = w2.fields["_d"]
    # Every other room center must be reachable (finite distance).
    for r in w.regions.leaves():
        room = r.metadata["room"]
        rrx0, rry0, rrx1, rry1 = room
        cx, cy = (rrx0 + rrx1) // 2, (rry0 + rry1) // 2
        assert np.isfinite(dist[cx, cy]), f"room at {(cx, cy)} unreachable"


def test_connect_straight_strategy_runs():
    w = (
        World(40, 40, seed=4)
        .fill("wall")
        .bsp(min_size=8)
        .rooms()
        .connect(corridor="straight")
    )
    assert (w.fields["terrain"] == "floor").any()


def test_connect_unknown_strategy_raises():
    w = World(40, 40, seed=4).fill("wall").bsp(min_size=8).rooms()
    with pytest.raises(ValueError, match="strategy"):
        w.connect(corridor="quantum")


# ---- Scoped partition/dungeon ops ------------------------------------------


def test_scoped_bsp_partitions_only_inside_region():
    """`.where(region=R).bsp(...)` splits R; the rest of the tree is untouched."""
    w = (
        World(80, 50, seed=1)
        .bsp(min_size=20)                # root splits into top-level leaves
    )
    leaves_before = w.regions.leaves()
    assert len(leaves_before) >= 2
    target_name = leaves_before[0].name
    target_bounds = leaves_before[0].bounds

    w2 = w.where(region=target_name).bsp(min_size=5)
    # The target now has its own subtree.
    target_after = w2.regions.find(target_name)
    assert target_after is not None
    assert not target_after.is_leaf
    # Sub-leaves stay within the target's bounds.
    tx0, ty0, tx1, ty1 = target_bounds
    for leaf in target_after.leaves():
        lx0, ly0, lx1, ly1 = leaf.bounds
        assert tx0 <= lx0 < lx1 <= tx1
        assert ty0 <= ly0 < ly1 <= ty1
    # Other top-level leaves are untouched.
    for leaf in leaves_before[1:]:
        assert w2.regions.find(leaf.name).is_leaf


def test_partition_ops_raise_on_mask_only_scope():
    """The 2b rule: bsp/voronoi/rooms/connect require a named region scope."""
    mask = np.ones((20, 20), dtype=bool)
    w = World(20, 20, seed=1)
    with pytest.raises(ValueError, match="named region scope"):
        w.where(mask).bsp(min_size=4)
    with pytest.raises(ValueError, match="named region scope"):
        w.where(mask).voronoi("v", n_cells=3)
    with pytest.raises(ValueError, match="named region scope"):
        w.fill("wall").where(mask).rooms()


def test_scoped_rooms_only_carves_inside_region():
    w = (
        World(60, 40, seed=2)
        .fill("wall")
        .bsp(min_size=15)
    )
    leaves_before = w.regions.leaves()
    target_name = leaves_before[0].name
    target = w.regions.find(target_name)
    tx0, ty0, tx1, ty1 = target.bounds

    w2 = w.where(region=target_name).rooms()
    terrain = w2.fields["terrain"]
    # Only the scoped region has floor; everything else is still wall.
    other_mask = np.ones(w.shape, dtype=bool)
    other_mask[tx0:tx1, ty0:ty1] = False
    assert (terrain[other_mask] == "wall").all()
    assert (terrain[tx0:tx1, ty0:ty1] == "floor").any()
