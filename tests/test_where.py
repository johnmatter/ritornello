import numpy as np
import pytest

from ritornello import World


def test_where_with_callable_predicate():
    w = World(8, 8).field("a", np.zeros((8, 8)))
    mask = np.zeros((8, 8), dtype=bool)
    mask[:4, :] = True
    w2 = w.where(lambda _: mask).field("a", np.ones((8, 8)))
    assert (w2.fields["a"][:4, :] == 1).all()
    assert (w2.fields["a"][4:, :] == 0).all()


def test_where_with_literal_mask():
    w = World(4, 4).field("a", np.zeros((4, 4)))
    mask = np.eye(4, dtype=bool)
    w2 = w.where(mask).field("a", np.ones((4, 4)))
    assert (np.diag(w2.fields["a"]) == 1).all()
    assert w2.fields["a"][0, 1] == 0


def test_where_with_region_name_rectangular():
    w = World(10, 10).field("a", np.zeros((10, 10)))
    w2 = w.where(region="world").field("a", np.ones((10, 10)))
    assert (w2.fields["a"] == 1).all()


def test_where_with_region_name_masked():
    w = World(20, 20, seed=1).voronoi("v", n_cells=4, relax=0)
    region = w.regions.root.children[0]
    w2 = w.where(region=region.name).fill(99.0, name="marker")
    arr = w2.fields["marker"]
    assert (arr[region.mask] == 99.0).all()
    assert (arr[~region.mask] == 0.0).all()


def test_where_unknown_region_raises():
    with pytest.raises(KeyError, match="not found"):
        World(8, 8).where(region="absent")


def test_where_requires_exactly_one_spec():
    w = World(8, 8)
    mask = np.zeros((8, 8), dtype=bool)
    with pytest.raises(TypeError):
        w.where()
    with pytest.raises(TypeError):
        w.where(mask, region="world")


def test_where_callable_returning_wrong_shape_raises():
    w = World(8, 8)
    with pytest.raises(ValueError, match="shape"):
        w.where(lambda _: np.zeros((4, 4), dtype=bool))


def test_where_field_preserves_outside():
    """Update applies only inside the mask; outside-mask values are preserved exactly."""
    initial = np.arange(16, dtype=np.float64).reshape(4, 4)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    w = World(4, 4).field("a", initial)
    w2 = w.where(mask).field("a", np.full((4, 4), 99.0))
    assert w2.fields["a"][0, 0] == 99.0
    # Every other cell preserved from the original.
    expected = initial.copy()
    expected[0, 0] = 99.0
    assert np.array_equal(w2.fields["a"], expected)


def test_where_fill_outside_preserved_for_string_field():
    w = World(4, 4).fill("wall")
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    w2 = w.where(mask).fill("water")
    assert w2.fields["terrain"][0, 0] == "water"
    assert w2.fields["terrain"][1, 1] == "wall"


def test_where_returns_scoped_world():
    """`.where(...)` returns a fresh World with mask and (optionally) scope_region set."""
    w = World(8, 8)
    mask = np.zeros((8, 8), dtype=bool)
    mask[:4, :] = True
    scoped = w.where(mask)
    assert scoped.mask is not None
    assert scoped.scope_region is None  # bare-mask scope
    assert np.array_equal(scoped.mask, mask)
    assert scoped.is_scoped


def test_where_region_sets_scope_region():
    w = World(20, 20, seed=1).voronoi("v", n_cells=3, relax=0)
    region = w.regions.root.children[0]
    scoped = w.where(region=region.name)
    assert scoped.scope_region is not None
    assert scoped.scope_region.name == region.name


def test_where_scope_is_sticky_across_ops():
    """Sticky scope: two field calls after .where() both write only inside the mask."""
    initial = np.zeros((4, 4))
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    w = (
        World(4, 4)
        .field("a", initial)
        .field("b", initial)
        .where(mask)
        .field("a", np.full((4, 4), 1.0))
        .field("b", np.full((4, 4), 2.0))
    )
    assert w.fields["a"][0, 0] == 1.0
    assert w.fields["b"][0, 0] == 2.0
    assert (w.fields["a"][1:, :] == 0).all()
    assert (w.fields["b"][1:, :] == 0).all()


def test_everywhere_pops_scope():
    """`.everywhere()` returns a World with no mask or scope_region."""
    w = World(8, 8).where(np.ones((8, 8), dtype=bool))
    assert w.is_scoped
    w2 = w.everywhere()
    assert not w2.is_scoped
    assert w2.mask is None
    assert w2.scope_region is None


def test_everywhere_on_unscoped_world_is_identity():
    w = World(8, 8)
    assert w.everywhere() is w


def test_everywhere_resumes_global_writes():
    """After `.everywhere()`, subsequent ops affect the whole domain again."""
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    w = (
        World(4, 4)
        .where(mask)
        .fill("inside")
        .everywhere()
        .fill("outside", name="other")
    )
    # Scoped fill only touched (0, 0); but unscoped subsequent fill is global.
    assert w.fields["terrain"][0, 0] == "inside"
    assert (w.fields["other"] == "outside").all()


def test_where_advances_spawn_counter():
    w0 = World(4, 4).field("a", np.zeros((4, 4)))
    w1 = w0.where(np.ones((4, 4), dtype=bool)).field("a", np.ones((4, 4)))
    assert w1.spawn_counter == w0.spawn_counter + 1
