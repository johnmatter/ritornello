"""Tests for `.erode(field=, n_droplets=, flow=, sediment=)`."""

import numpy as np
import pytest

from ritornello import World


def _cone(W: int, H: int, peak: float = 5.0) -> np.ndarray:
    """A radial cone centered on the grid — classic erosion test fixture."""
    cx, cy = W / 2.0, H / 2.0
    x, y = np.indices((W, H))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = float(np.max(r))
    return peak * (1.0 - r / r_max)


def _sloped_plane(W: int, H: int, seed: int = 0) -> np.ndarray:
    """A plane sloping down +x, with small noise — gives droplets a clear bias."""
    rng = np.random.default_rng(seed)
    plane = np.tile(np.linspace(10.0, 0.0, W).reshape(W, 1), (1, H))
    return plane + rng.normal(0.0, 0.05, size=(W, H))


def test_erode_smooths_a_cone():
    """Droplets descending a cone should lower the peak and feed a moat."""
    W, H = 40, 40
    cone = _cone(W, H, peak=5.0)
    w = World(W, H, seed=1).field("elev", lambda _: cone.copy()).erode(
        "elev", n_droplets=500
    )
    eroded = w.fields["elev"]
    peak_before = cone.max()
    peak_after = eroded.max()
    assert peak_after < peak_before, "erosion should drop the peak"
    # Some cells (downslope deposits) must rise above the original cone height.
    assert (eroded > cone + 1e-6).any(), "expected deposition somewhere"


def test_erode_writes_flow_and_sediment_by_default():
    w = (
        World(30, 30, seed=2)
        .field("elev", lambda _: _cone(30, 30))
        .erode("elev", n_droplets=200)
    )
    assert "flow" in w.fields
    assert "sediment" in w.fields
    assert w.fields["flow"].sum() > 0
    sed = w.fields["sediment"]
    assert (sed > 0).any() and (sed < 0).any(), "sediment has deposits + erosions"


def test_erode_flow_concentrates_in_channels():
    """On a sloped plane with noise, high-flow cells should outnumber zero-flow
    cells by less than the random-baseline would predict — i.e. droplets pile
    into a small subset of cells (channels) rather than spreading uniformly."""
    W, H = 60, 60
    w = (
        World(W, H, seed=3)
        .field("elev", lambda _: _sloped_plane(W, H, seed=3))
        .erode("elev", n_droplets=2000)
    )
    f = w.fields["flow"]
    # Channeling ⇒ flow distribution is heavy-tailed: the top 5% of cells
    # should hold a disproportionate share of the total flow. A uniform
    # distribution would give 5%; we expect at least 3× that.
    sorted_flow = np.sort(f.ravel())[::-1]
    top5 = sorted_flow[: int(0.05 * f.size)].sum()
    total = f.sum()
    assert top5 / total > 0.15, "top 5% of cells should hold >15% of total flow"


def test_erode_skip_flow_and_sediment():
    w = (
        World(20, 20, seed=4)
        .field("elev", lambda _: _cone(20, 20))
        .erode("elev", n_droplets=100, flow=None, sediment=None)
    )
    assert "flow" not in w.fields
    assert "sediment" not in w.fields
    assert "elev" in w.fields


def test_erode_rename_aux_fields():
    w = (
        World(20, 20, seed=5)
        .field("elev", lambda _: _cone(20, 20))
        .erode("elev", n_droplets=100, flow="rivers", sediment="delta")
    )
    assert "rivers" in w.fields and "delta" in w.fields
    assert "flow" not in w.fields and "sediment" not in w.fields


def test_erode_is_additive_when_repeated():
    """Two .erode() calls should accumulate flow (sum of per-run counts)."""
    base = World(25, 25, seed=6).field("elev", lambda _: _cone(25, 25))
    once = base.erode("elev", n_droplets=200)
    twice = once.erode("elev", n_droplets=200)
    assert twice.fields["flow"].sum() > once.fields["flow"].sum()
    # Roughly double — additive within droplet-walk-length variance.
    assert twice.fields["flow"].sum() == pytest.approx(
        2 * once.fields["flow"].sum(), rel=0.5
    )


def test_erode_respects_mask_scope():
    """Inside `.where(left_half)`, the right half stays bit-identical."""
    W, H = 30, 30
    base_elev = _cone(W, H)
    w0 = World(W, H, seed=7).field("elev", lambda _: base_elev.copy())
    scope = np.zeros((W, H), dtype=bool)
    scope[: W // 2, :] = True
    w1 = w0.where(scope).erode("elev", n_droplets=400).everywhere()
    assert np.array_equal(w1.fields["elev"][W // 2 :, :], base_elev[W // 2 :, :])
    # Left half should have been disturbed somewhere.
    left_diff = w1.fields["elev"][: W // 2, :] - base_elev[: W // 2, :]
    assert np.abs(left_diff).max() > 0


def test_erode_unknown_field_raises():
    w = World(10, 10)
    with pytest.raises(KeyError, match="not found"):
        w.erode("missing", n_droplets=10)


def test_erode_non_numeric_field_raises():
    w = World(10, 10).field("terrain", lambda _: np.zeros((10, 10), dtype=object))
    with pytest.raises(TypeError, match="numeric"):
        w.erode("terrain", n_droplets=10)


def test_erode_unknown_algorithm_raises():
    w = World(10, 10).field("elev", lambda _: _cone(10, 10))
    with pytest.raises(ValueError, match="unknown algorithm"):
        w.erode("elev", n_droplets=10, algorithm="glacial")


def test_erode_deterministic_under_seed():
    """Same seed + same chain ⇒ bit-identical eroded elevation and flow."""
    def chain(seed):
        return (
            World(20, 20, seed=seed)
            .field("elev", lambda _: _cone(20, 20))
            .erode("elev", n_droplets=200)
        )

    a, b = chain(11), chain(11)
    assert np.array_equal(a.fields["elev"], b.fields["elev"])
    assert np.array_equal(a.fields["flow"], b.fields["flow"])


def test_erode_advances_spawn_counter():
    w0 = World(10, 10).field("elev", lambda _: _cone(10, 10))
    w1 = w0.erode("elev", n_droplets=10)
    assert w1.spawn_counter == w0.spawn_counter + 1
