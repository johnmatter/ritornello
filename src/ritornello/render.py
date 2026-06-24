"""Rendering backends. Only matplotlib in v0; see design doc for the deferred viewer story."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .world import World


def render_matplotlib(
    world: "World",
    *,
    field: str | None = None,
    regions: bool = False,
    cmap: str = "viridis",
    show: bool = True,
    ax=None,
):
    """Render a named field with optional region-bounds overlay.

    Returns the matplotlib Figure so tests and demo scripts can save or inspect it.
    World fields are indexed `(x, y)`; imshow renders rows-then-cols, so we transpose
    and set `origin='lower'` to make visual axes match world coordinates.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    name = field if field is not None else _default_field(world)
    arr = world.fields[name]

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    img = ax.imshow(arr.T, origin="lower", cmap=cmap, interpolation="nearest")
    fig.colorbar(img, ax=ax)

    if regions:
        for r in world.regions.leaves():
            x0, y0, x1, y1 = r.bounds
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor="white",
                    linewidth=0.5,
                )
            )

    ax.set_xlim(-0.5, world.width - 0.5)
    ax.set_ylim(-0.5, world.height - 0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{name} ({world.width}x{world.height})")

    if show:
        plt.show()
    return fig


def _default_field(world: "World") -> str:
    names = list(world.fields.keys())
    if not names:
        raise ValueError("World has no fields to render; pass field=...")
    if len(names) > 1:
        raise ValueError(
            f"World has multiple fields {names!r}; pass field= to disambiguate"
        )
    return names[0]
