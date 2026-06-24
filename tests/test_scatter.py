import numpy as np
import pytest

from ritornello import World


def test_scatter_places_exact_count():
    w = World(20, 20, seed=1).scatter("tree", n=15)
    assert w.fields["tree"].sum() == 15


def test_scatter_is_additive():
    w = (
        World(20, 20, seed=1)
        .scatter("tree", n=10)
        .scatter("tree", n=5)
    )
    assert w.fields["tree"].sum() == 15


def test_scatter_respects_where_callable():
    """Predicate restricts placement to the left half."""
    def left_half(world):
        mask = np.zeros(world.shape, dtype=bool)
        mask[: world.width // 2, :] = True
        return mask

    w = World(10, 10, seed=2).scatter("p", n=20, where=left_half)
    placed = w.fields["p"]
    assert placed.sum() == 20
    assert not placed[5:, :].any()


def test_scatter_respects_where_ndarray():
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, 0] = True
    mask[1, 1] = True
    w = World(8, 8, seed=3).scatter("p", n=2, where=mask)
    assert w.fields["p"][0, 0]
    assert w.fields["p"][1, 1]
    assert w.fields["p"].sum() == 2


def test_scatter_too_many_points_raises():
    with pytest.raises(ValueError, match="available"):
        World(4, 4).scatter("p", n=20)  # only 16 cells available


def test_scatter_existing_layer_must_be_bool():
    w = World(4, 4).field("p", np.zeros((4, 4)))  # float layer
    with pytest.raises(TypeError, match="bool"):
        w.scatter("p", n=2)


def test_scatter_deterministic_under_seed():
    a = World(20, 20, seed=42).scatter("p", n=10)
    b = World(20, 20, seed=42).scatter("p", n=10)
    assert np.array_equal(a.fields["p"], b.fields["p"])


def test_scatter_advances_spawn_counter():
    w0 = World(8, 8)
    w1 = w0.scatter("p", n=3)
    assert w1.spawn_counter == w0.spawn_counter + 1


# ---- Scoped scatter --------------------------------------------------------
# Per-leaf-region scatter moves to .foreach(region=R).scatter(...) in a later
# commit; uniform-across-scope is the only behavior `.where(...).scatter(...)`
# offers now.


def test_scoped_scatter_restricted_to_region_mask():
    w = World(40, 40, seed=1).voronoi("cells", n_cells=4, relax=1)
    leaf = w.regions.root.children[0]
    w2 = w.where(region=leaf.name).scatter("tree", n=5)
    assert w2.fields["tree"].sum() == 5
    # All points fall inside the scoped region.
    assert ((w2.fields["tree"]) & ~leaf.mask).sum() == 0


def test_scoped_scatter_uniform_under_mask():
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5, :] = True
    w = World(10, 10, seed=4).where(mask).scatter("p", n=7)
    assert w.fields["p"].sum() == 7
    assert not w.fields["p"][5:, :].any()


def test_scoped_scatter_intersects_where_predicate():
    """An explicit where= AND-composes with the scope mask."""
    scope = np.zeros((10, 10), dtype=bool)
    scope[:, :8] = True
    where = np.zeros((10, 10), dtype=bool)
    where[:, 4:] = True
    w = World(10, 10, seed=5).where(scope).scatter("p", n=10, where=where)
    placed = w.fields["p"]
    assert placed.sum() == 10
    # Placements only land inside scope ∩ where, i.e. columns 4..7.
    assert not placed[:, :4].any()
    assert not placed[:, 8:].any()


# ---- .foreach iteration scope ----------------------------------------------


def test_foreach_scatter_places_n_per_leaf():
    """`.foreach(region=R).scatter(n=K)` places K points in each leaf under R."""
    w = World(40, 40, seed=1).voronoi("cells", n_cells=4, relax=1)
    leaves = w.regions.root.children
    n_per_leaf = 3
    w2 = w.foreach(region="world").scatter("tree", n=n_per_leaf)
    assert w2.fields["tree"].sum() == n_per_leaf * len(leaves)
    for leaf in leaves:
        assert (w2.fields["tree"] & leaf.mask).sum() == n_per_leaf


def test_foreach_is_sticky_across_chained_scatters():
    """A second .scatter() after .foreach() also iterates per leaf."""
    w = World(40, 40, seed=2).voronoi("cells", n_cells=3, relax=1)
    leaves = w.regions.root.children
    w2 = (
        w.foreach(region="world")
        .scatter("a", n=2)
        .scatter("b", n=1)
    )
    assert w2.fields["a"].sum() == 2 * len(leaves)
    assert w2.fields["b"].sum() == 1 * len(leaves)


def test_foreach_unknown_region_raises():
    with pytest.raises(KeyError, match="not found"):
        World(8, 8).foreach(region="absent")


def test_everywhere_after_foreach_resumes_global():
    w = (
        World(40, 40, seed=3)
        .voronoi("cells", n_cells=3, relax=1)
        .foreach(region="world")
        .scatter("per_leaf", n=2)
        .everywhere()
        .scatter("global", n=5)
    )
    assert w.fields["global"].sum() == 5  # not iterated
