import numpy as np
import pytest

from ritornello import Region, RegionTree, World


def test_world_construction_minimal():
    w = World(64, 48)
    assert w.width == 64
    assert w.height == 48
    assert w.shape == (64, 48)
    assert w.seed == 0
    assert dict(w.fields) == {}
    assert isinstance(w.regions, RegionTree)
    assert w.regions.root.bounds == (0, 0, 64, 48)


def test_world_construction_with_seed():
    w = World(32, 32, seed=42)
    assert w.seed == 42


def test_world_is_frozen():
    w = World(8, 8)
    with pytest.raises(Exception):
        w.width = 999  # frozen dataclass must reject attribute set


def test_world_fields_mapping_is_immutable_view():
    w = World(8, 8)
    with pytest.raises(TypeError):
        w.fields["x"] = np.zeros((8, 8))


def test_with_field_does_not_mutate_original():
    w0 = World(8, 8)
    arr = np.ones((8, 8))
    w1 = w0._with_field("elevation", arr)
    assert "elevation" not in w0.fields
    assert "elevation" in w1.fields
    assert w1.fields["elevation"] is arr


def test_replace_does_not_mutate_original():
    w0 = World(8, 8, seed=1)
    w1 = w0._replace(seed=2)
    assert w0.seed == 1
    assert w1.seed == 2
    assert w0 is not w1


def test_spawn_is_deterministic_under_seed():
    w_a = World(8, 8, seed=7)
    w_b = World(8, 8, seed=7)
    rng_a, _ = w_a._spawn()
    rng_b, _ = w_b._spawn()
    assert rng_a.random() == rng_b.random()


def test_spawn_substreams_are_independent_across_counter():
    w0 = World(8, 8, seed=7)
    rng_first, w1 = w0._spawn()
    rng_second, _ = w1._spawn()
    # Different counter values produce different substreams.
    assert rng_first.random() != rng_second.random()


def test_spawn_returns_successor_with_bumped_counter():
    w0 = World(8, 8, seed=7)
    _, w1 = w0._spawn()
    assert w1.spawn_counter == w0.spawn_counter + 1


def test_spawn_does_not_advance_self():
    w0 = World(8, 8, seed=7)
    rng_a, _ = w0._spawn()
    rng_b, _ = w0._spawn()
    # Re-spawning from the same World yields the same substream (counter unchanged).
    assert rng_a.random() == rng_b.random()


def test_region_tree_leaves_initial():
    w = World(10, 10)
    leaves = w.regions.leaves()
    assert len(leaves) == 1
    assert leaves[0].bounds == (0, 0, 10, 10)


def test_region_walk_and_find():
    child_a = Region(name="a", bounds=(0, 0, 5, 10))
    child_b = Region(name="b", bounds=(5, 0, 10, 10))
    root = Region(name="root", bounds=(0, 0, 10, 10), children=(child_a, child_b))
    tree = RegionTree(root=root)
    assert tree.find("a") is child_a
    assert tree.find("missing") is None
    assert [r.name for r in root.walk()] == ["root", "a", "b"]
    assert [r.name for r in root.leaves()] == ["a", "b"]


def test_region_geometry():
    r = Region(name="x", bounds=(2, 3, 12, 13))
    assert r.width == 10
    assert r.height == 10
    assert r.area == 100
    assert r.is_leaf


def test_sample_indirection():
    w0 = World(4, 4)
    arr = np.arange(16).reshape(4, 4)
    w1 = w0._with_field("v", arr)
    assert w1.sample(2, 1, "v") == arr[2, 1]
