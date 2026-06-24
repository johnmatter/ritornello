"""Tests for `.flood(field=, sea_level=, water=, water_depth=)`."""

import numpy as np
import pytest

from ritornello import World


def _flat_with_pit(W: int, H: int, plain: float = 5.0, pit: float = 1.0) -> np.ndarray:
    """Flat plane with a 2×2 depression in the middle."""
    arr = np.full((W, H), plain, dtype=np.float64)
    cx, cy = W // 2, H // 2
    arr[cx : cx + 2, cy : cy + 2] = pit
    return arr


def _sloped_below_sea(W: int, H: int, base: float = -2.0) -> np.ndarray:
    """Flat plane entirely below sea level — everything should flood."""
    return np.full((W, H), base, dtype=np.float64)


def test_flood_fills_a_pit():
    """A closed 2×2 depression should fill exactly to its spill level."""
    W, H = 10, 10
    elev = _flat_with_pit(W, H, plain=5.0, pit=1.0)
    w = (
        World(W, H, seed=1)
        .field("elevation", lambda _: elev.copy())
        .flood(sea_level=None)  # pit-fill only
    )
    depth = w.fields["water_depth"]
    wet = w.fields["water"]
    cx, cy = W // 2, H // 2
    # Pit cells filled to spill (5.0) ⇒ depth = 4.0
    assert np.allclose(depth[cx : cx + 2, cy : cy + 2], 4.0)
    assert wet[cx : cx + 2, cy : cy + 2].all()
    # Everywhere else is dry.
    dry_mask = np.ones((W, H), dtype=bool)
    dry_mask[cx : cx + 2, cy : cy + 2] = False
    assert (depth[dry_mask] == 0.0).all()
    assert not wet[dry_mask].any()


def test_flood_writes_water_and_depth_by_default():
    w = (
        World(20, 20, seed=2)
        .field("elevation", lambda _: _flat_with_pit(20, 20))
        .flood(sea_level=None)
    )
    assert "water" in w.fields
    assert "water_depth" in w.fields
    assert w.fields["water"].dtype == bool
    assert w.fields["water_depth"].dtype == np.float64


def test_flood_ocean_floods_below_sea_level():
    """All cells below sea_level should be wet."""
    W, H = 10, 10
    elev = _sloped_below_sea(W, H, base=-2.0)
    w = (
        World(W, H, seed=3)
        .field("elevation", lambda _: elev.copy())
        .flood(sea_level=0.0)
    )
    assert w.fields["water"].all()
    assert np.allclose(w.fields["water_depth"], 2.0)


def test_flood_sea_level_none_skips_ocean():
    """Sub-sea-level cells stay dry when sea_level=None."""
    elev = _sloped_below_sea(10, 10, base=-2.0)
    w = (
        World(10, 10, seed=4)
        .field("elevation", lambda _: elev.copy())
        .flood(sea_level=None)
    )
    assert not w.fields["water"].any()
    assert (w.fields["water_depth"] == 0.0).all()


def test_flood_ocean_and_lake_coexist():
    """A world with both a sub-sea region and an inland pit floods both."""
    W, H = 20, 20
    # Left half dips below sea, right half has a hill with a pit on top.
    elev = np.full((W, H), 2.0, dtype=np.float64)
    elev[:W // 2, :] = -1.0          # ocean half
    elev[15:17, 8:10] = 0.5          # pit on right plateau (spill = 2.0)
    w = (
        World(W, H, seed=5)
        .field("elevation", lambda _: elev.copy())
        .flood(sea_level=0.0)
    )
    wet = w.fields["water"]
    depth = w.fields["water_depth"]
    # Ocean half is wet to depth 1.
    assert wet[: W // 2, :].all()
    assert np.allclose(depth[: W // 2, :], 1.0)
    # Inland pit is wet to depth 1.5.
    assert wet[15:17, 8:10].all()
    assert np.allclose(depth[15:17, 8:10], 1.5)
    # Plateau between pit and dry ocean shore is dry.
    assert not wet[W // 2 + 1, 0]


def test_flood_no_pit_no_sea_is_all_dry():
    """A monotone plane with sea_level below the minimum should be all dry."""
    elev = np.tile(np.linspace(1.0, 10.0, 15).reshape(15, 1), (1, 15))
    w = (
        World(15, 15, seed=6)
        .field("elevation", lambda _: elev.copy())
        .flood(sea_level=0.0)
    )
    assert not w.fields["water"].any()


def test_flood_skip_water_field():
    w = (
        World(10, 10, seed=7)
        .field("elevation", lambda _: _flat_with_pit(10, 10))
        .flood(sea_level=None, water=None)
    )
    assert "water" not in w.fields
    assert "water_depth" in w.fields


def test_flood_skip_water_depth_field():
    w = (
        World(10, 10, seed=8)
        .field("elevation", lambda _: _flat_with_pit(10, 10))
        .flood(sea_level=None, water_depth=None)
    )
    assert "water_depth" not in w.fields
    assert "water" in w.fields


def test_flood_rename_aux_fields():
    w = (
        World(10, 10, seed=9)
        .field("elevation", lambda _: _flat_with_pit(10, 10))
        .flood(sea_level=None, water="wet", water_depth="depth")
    )
    assert "wet" in w.fields and "depth" in w.fields
    assert "water" not in w.fields and "water_depth" not in w.fields


def test_flood_respects_mask_scope():
    """Inside `.where(left_half)`, the right half stays dry even with a sub-sea
    elevation there — and the in-mask pit still fills."""
    W, H = 20, 20
    elev = np.full((W, H), -1.0, dtype=np.float64)  # whole thing below sea
    w0 = World(W, H, seed=10).field("elevation", lambda _: elev.copy())
    left = np.zeros((W, H), dtype=bool)
    left[: W // 2, :] = True
    w1 = w0.where(left).flood(sea_level=0.0).everywhere()
    depth = w1.fields["water_depth"]
    wet = w1.fields["water"]
    # In-mask half is wet.
    assert wet[: W // 2, :].all()
    assert np.allclose(depth[: W // 2, :], 1.0)
    # Out-of-mask half reports dry, even though elevation is sub-sea.
    assert not wet[W // 2 :, :].any()
    assert (depth[W // 2 :, :] == 0.0).all()


def test_flood_overwrites_on_repeat():
    """Two flood() calls on the same elevation give the same answer (not double)."""
    base = World(10, 10, seed=11).field(
        "elevation", lambda _: _flat_with_pit(10, 10)
    )
    once = base.flood(sea_level=None)
    twice = once.flood(sea_level=None)
    assert np.array_equal(once.fields["water_depth"], twice.fields["water_depth"])
    assert np.array_equal(once.fields["water"], twice.fields["water"])


def test_flood_unknown_field_raises():
    w = World(10, 10)
    with pytest.raises(KeyError, match="not found"):
        w.flood("missing")


def test_flood_non_numeric_field_raises():
    w = World(10, 10).field(
        "terrain", lambda _: np.zeros((10, 10), dtype=object)
    )
    with pytest.raises(TypeError, match="numeric"):
        w.flood("terrain")


def test_flood_advances_spawn_counter():
    w0 = World(10, 10).field("elevation", lambda _: _flat_with_pit(10, 10))
    w1 = w0.flood(sea_level=None)
    assert w1.spawn_counter == w0.spawn_counter + 1
