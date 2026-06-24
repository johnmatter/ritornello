import numpy as np

from ritornello import World


def test_voronoi_field_shape_and_dtype():
    w = World(32, 32, seed=1).voronoi("cells", n_cells=8, relax=0)
    arr = w.fields["cells"]
    assert arr.shape == (32, 32)
    assert arr.dtype == np.int32


def test_voronoi_cell_count():
    w = World(40, 40, seed=2).voronoi("cells", n_cells=12, relax=1)
    arr = w.fields["cells"]
    # All labels in [0, 12)
    assert arr.min() >= 0
    assert arr.max() < 12


def test_voronoi_regions_attached_to_root():
    n = 10
    w = World(40, 40, seed=3).voronoi("cells", n_cells=n, relax=1)
    children = w.regions.root.children
    assert 1 <= len(children) <= n  # some cells may be empty
    root_name = w.regions.root.name
    for r in children:
        assert r.name.startswith(f"{root_name}/voronoi/")
        assert r.mask is not None
        assert r.mask.shape == (40, 40)


def test_voronoi_children_inherit_parent_prefix_when_scoped():
    """Nested voronoi names compose: world/voronoi/0 → world/voronoi/0/voronoi/k."""
    w = World(40, 40, seed=4).voronoi("outer", n_cells=2, relax=0)
    parent_name = w.regions.root.children[0].name
    w2 = w.where(region=parent_name).voronoi("inner", n_cells=3, relax=0)
    parent_after = w2.regions.find(parent_name)
    for child in parent_after.children:
        assert child.name.startswith(f"{parent_name}/voronoi/")


def test_voronoi_masks_partition_the_domain():
    w = World(30, 30, seed=4).voronoi("cells", n_cells=6, relax=2)
    coverage = np.zeros((30, 30), dtype=int)
    for r in w.regions.root.children:
        coverage = coverage + r.mask.astype(int)
    assert (coverage == 1).all()


def test_voronoi_deterministic_under_seed():
    a = World(40, 40, seed=9).voronoi("c", n_cells=10, relax=2)
    b = World(40, 40, seed=9).voronoi("c", n_cells=10, relax=2)
    assert np.array_equal(a.fields["c"], b.fields["c"])


def test_voronoi_relaxation_changes_field():
    a = World(40, 40, seed=5).voronoi("c", n_cells=8, relax=0)
    b = World(40, 40, seed=5).voronoi("c", n_cells=8, relax=3)
    # Same starting seed, but relaxation moves sites and rewrites the partition.
    assert not np.array_equal(a.fields["c"], b.fields["c"])


def test_voronoi_advances_spawn_counter():
    w0 = World(40, 40)
    w1 = w0.voronoi("c", n_cells=5, relax=0)
    assert w1.spawn_counter == w0.spawn_counter + 1


# ---- Scoped voronoi --------------------------------------------------------


def test_scoped_voronoi_partitions_only_inside_region():
    """`.where(region=R).voronoi(...)` partitions R; cells outside stay -1 / preserved."""
    import numpy as np

    # First, carve a region we can scope to.
    w = World(50, 50, seed=1).voronoi("cells", n_cells=2, relax=0)
    target_name = w.regions.root.children[0].name
    target = w.regions.find(target_name)

    w2 = w.where(region=target_name).voronoi("sub", n_cells=3, relax=1)

    # `sub` field has labels >= 0 only inside the target mask.
    sub = w2.fields["sub"]
    assert (sub[target.mask] >= 0).all()
    assert (sub[~target.mask] == -1).all()

    # Target gained children named under `{target}/voronoi/k`.
    target_after = w2.regions.find(target_name)
    assert len(target_after.children) > 0
    for c in target_after.children:
        # Each child's mask is a subset of the parent target's mask.
        assert (c.mask & ~target.mask).sum() == 0
