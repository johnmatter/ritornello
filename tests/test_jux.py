"""Tests for `.jux(fn, axis=)` and its composition with other scope strategies."""

import numpy as np
import pytest

from ritornello import World


# ---- Basic jux ------------------------------------------------------------


def test_jux_with_identity_scatters_on_both_halves():
    """`.jux(identity).scatter(n=K)` places K on the left half and K on the right."""
    w = World(20, 20, seed=1).jux(lambda x: x).scatter("tree", n=5)
    placed = w.fields["tree"]
    # K trees on each half: total 2K.
    assert placed.sum() == 10
    assert placed[:10, :].sum() == 5
    assert placed[10:, :].sum() == 5


def test_jux_default_axis_is_x():
    w = World(20, 20, seed=2).jux(lambda x: x).scatter("p", n=3)
    placed = w.fields["p"]
    assert placed[:10, :].sum() == 3
    assert placed[10:, :].sum() == 3


def test_jux_axis_y_splits_vertically():
    w = World(20, 20, seed=3).jux(lambda x: x, axis="y").scatter("p", n=4)
    placed = w.fields["p"]
    assert placed[:, :10].sum() == 4
    assert placed[:, 10:].sum() == 4


def test_jux_unknown_axis_raises():
    with pytest.raises(ValueError, match="axis"):
        World(8, 8).jux(lambda x: x, axis="z").scatter("p", n=1)


def test_jux_fn_runs_on_second_half_only():
    """fn's side effects (here: scatter into a *different* layer) are
    confined to the second half by the post-op mask restoration."""
    w = (
        World(20, 20, seed=4)
        .jux(lambda x: x.scatter("bird", n=2))
        .scatter("tree", n=5)
    )
    trees = w.fields["tree"]
    birds = w.fields["bird"]
    # Trees on both halves.
    assert trees.sum() == 10
    # Birds only on the second (right) half.
    assert birds[:10, :].sum() == 0
    assert birds[10:, :].sum() == 2


# ---- Stickiness + .everywhere() ------------------------------------------


def test_jux_is_sticky_across_chained_scatters():
    """A second .scatter() after .jux() also splits left/right."""
    w = (
        World(20, 20, seed=5)
        .jux(lambda x: x)
        .scatter("a", n=3)
        .scatter("b", n=2)
    )
    assert w.fields["a"][:10, :].sum() == 3
    assert w.fields["a"][10:, :].sum() == 3
    assert w.fields["b"][:10, :].sum() == 2
    assert w.fields["b"][10:, :].sum() == 2


def test_everywhere_pops_jux():
    w = (
        World(20, 20, seed=6)
        .jux(lambda x: x)
        .scatter("split", n=3)
        .everywhere()
        .scatter("whole", n=5)
    )
    # Split layer: K on each side.
    assert w.fields["split"].sum() == 6
    # Whole layer: just N global points, no doubling.
    assert w.fields["whole"].sum() == 5


# ---- Composition with .where() -------------------------------------------


def test_jux_splits_within_existing_where_scope():
    """.where(R).jux(fn) splits the *masked* region, not the full domain."""
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, :] = True  # x in [5, 15)
    w = World(20, 20, seed=7).where(mask).jux(lambda x: x).scatter("p", n=4)
    placed = w.fields["p"]
    # All points inside the mask.
    assert placed[mask].sum() == 8
    # Geometric split bisects at x=10 (W//2), AND'd with the mask.
    # First half: mask & (x<10) = x in [5,10). Second half: x in [10,15).
    assert placed[5:10, :].sum() == 4
    assert placed[10:15, :].sum() == 4
    # Nothing outside the original mask.
    assert placed[~mask].sum() == 0


# ---- Composition with .foreach() -----------------------------------------


def _world_with_top_bottom_leaves(W: int = 40, H: int = 40, seed: int = 1) -> World:
    """Build a World whose root has two leaves split horizontally (top/bottom),
    so each leaf spans the full x-range — both halves of an x-axis `.jux`
    are guaranteed to contain cells inside every leaf."""
    from ritornello.regions import Region, RegionTree

    top = Region(name="world/top", bounds=(0, 0, W, H // 2))
    bot = Region(name="world/bot", bounds=(0, H // 2, W, H))
    root = Region(name="world", bounds=(0, 0, W, H), children=(top, bot))
    return World(W, H, seed=seed, regions=RegionTree(root=root))


def test_foreach_then_jux_iterates_then_splits_each_leaf():
    """`.foreach(R).jux(fn).scatter(n=K)`: for each leaf of R, split in half
    and scatter K on each side. Total: 2K per leaf."""
    w = _world_with_top_bottom_leaves(seed=8)
    leaves = list(w.regions.root.leaves())
    assert len(leaves) == 2
    K = 3
    w2 = w.foreach(region="world").jux(lambda x: x).scatter("tree", n=K)
    placed = w2.fields["tree"]
    # 2K per leaf (K per half), 2 leaves → 4K total.
    assert placed.sum() == 2 * K * len(leaves)
    # Each leaf carries 2K placements; each leaf-half carries K.
    W, H = w.shape
    for leaf in leaves:
        y0, y1 = leaf.bounds[1], leaf.bounds[3]
        assert placed[:, y0:y1].sum() == 2 * K
        assert placed[: W // 2, y0:y1].sum() == K
        assert placed[W // 2 :, y0:y1].sum() == K


def test_jux_then_foreach_splits_then_iterates_each_half():
    """`.jux(fn).foreach(R).scatter(n=K)`: bisect domain, and inside each
    half iterate per leaf of R, placing K per (half ∩ leaf)."""
    w = _world_with_top_bottom_leaves(seed=9)
    leaves = list(w.regions.root.leaves())
    K = 3
    w2 = w.jux(lambda x: x).foreach(region="world").scatter("tree", n=K)
    placed = w2.fields["tree"]
    # K per (half ∩ leaf); 2 halves × 2 leaves = 4 intersections → 4K total.
    assert placed.sum() == 2 * K * len(leaves)
    W, H = w.shape
    for leaf in leaves:
        y0, y1 = leaf.bounds[1], leaf.bounds[3]
        # K on the left half of this leaf, K on the right half.
        assert placed[: W // 2, y0:y1].sum() == K
        assert placed[W // 2 :, y0:y1].sum() == K


# ---- Determinism ---------------------------------------------------------


def test_jux_is_deterministic_under_seed():
    a = World(20, 20, seed=42).jux(lambda x: x).scatter("p", n=5)
    b = World(20, 20, seed=42).jux(lambda x: x).scatter("p", n=5)
    assert np.array_equal(a.fields["p"], b.fields["p"])
