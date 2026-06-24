import matplotlib
matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ritornello import World, noise  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_render_single_field():
    w = World(16, 12, seed=1).field("elev", noise.fbm(octaves=3, scale=10))
    fig = w.render(show=False)
    assert fig is not None
    ax = fig.axes[0]
    assert ax.get_title().startswith("elev")


def test_render_named_field():
    w = (
        World(16, 12, seed=1)
        .field("a", np.zeros((16, 12)))
        .field("b", np.ones((16, 12)))
    )
    fig = w.render(field="b", show=False)
    assert fig.axes[0].get_title().startswith("b")


def test_render_no_fields_raises():
    w = World(8, 8)
    with pytest.raises(ValueError, match="no fields"):
        w.render(show=False)


def test_render_multiple_fields_requires_disambiguation():
    w = (
        World(8, 8)
        .field("a", np.zeros((8, 8)))
        .field("b", np.zeros((8, 8)))
    )
    with pytest.raises(ValueError, match="multiple"):
        w.render(show=False)


def test_render_with_regions_overlay():
    w = World(16, 12).field("a", np.zeros((16, 12)))
    fig = w.render(show=False, regions=True)
    # The root region produces one Rectangle patch.
    patches = [p for p in fig.axes[0].patches]
    assert len(patches) == 1


def test_render_unknown_backend():
    w = World(4, 4).field("a", np.zeros((4, 4)))
    with pytest.raises(ValueError, match="backend"):
        w.render(backend="tcod", show=False)
