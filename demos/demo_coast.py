"""Beaches and ports via .erode() + .flood() composition.

Pipeline:
1. fbm noise → elevation
2. .erode(n_droplets=...) → carves valleys, emits `sediment` deposits
3. .flood(sea_level=0.0) → oceans + lakes in one pass; emits `water` + `water_depth`
4. derived `beach` field — dry shore cells where erosion left sediment
5. .scatter(port, n=..., where=beach & ocean) → ports only on coastal beaches

The 2×2 figure walks through it: eroded terrain, water mask, beach derivation,
final composed map with ports.

What this demo is making the case for: once `.erode()` and `.flood()` both
write their auxiliary fields, downstream features fall out as one-line numpy
recipes. The beach derivation isn't its own operator — it's a `.field()` call
that composes prior outputs. Likewise the ocean/lake distinction: instead of
`.flood()` returning a `water_kind` field, callers derive it on demand from
the connected components of `water`. That composability is the point of the
field-stack design.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, label

from ritornello import World, noise


def _beach_recipe(world: World) -> np.ndarray:
    """Beach cells: dry, adjacent to water, with net erosion deposits.

    `binary_dilation(water) & ~water` gives the one-cell-wide shoreline ring.
    Filtering by `sediment > threshold` keeps only the side where droplets
    dropped their load — naturally selecting deltas and accreted shores over
    cliff faces (which had material *removed*). This intentionally includes
    lake shores; the ocean restriction is applied later, at the `port` scatter.
    """
    water = world.fields["water"]
    sediment = world.fields["sediment"]
    shore = binary_dilation(water, iterations=1) & ~water
    return shore & (sediment > 0.001)


def _ocean(world: World) -> np.ndarray:
    """Ocean cells: water connected to the grid boundary.

    Lakes are water cells in connected components that don't touch the edge.
    Computed on demand from `water` rather than baked into `.flood()` so the
    library stays small and users keep flexibility (some games want lake-ports
    too). 4-connected `scipy.ndimage.label`, then filter to the components
    that have any cell on the grid boundary.
    """
    water = world.fields["water"]
    labels, _ = label(water)
    edge = np.concatenate(
        [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
    )
    ocean_ids = np.unique(edge[edge > 0])
    return np.isin(labels, ocean_ids)


def _ocean_beach(world: World) -> np.ndarray:
    """Beach cells whose adjacent water is ocean, not a lake.

    Beach is *dry* and ocean is *wet*, so we can't intersect them directly.
    Dilate the ocean by one cell to grow it onto the dry side; the overlap
    with `beach` is the ocean-facing portion of the shoreline.
    """
    return world.fields["beach"] & binary_dilation(_ocean(world), iterations=1)


def main() -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    sea_level = 0.0
    n_ports = 8
    n_droplets = 8_000

    world = (
        World(160, 120, seed=11)
        .field("elevation", noise.fbm(octaves=6, scale=45))
        .erode(n_droplets=n_droplets)
        .flood(sea_level=sea_level)
        .field("beach", _beach_recipe)
        .scatter("port", n=n_ports, where=_ocean_beach)
    )

    elev = world.fields["elevation"]
    water = world.fields["water"]
    depth = world.fields["water_depth"]
    beach = world.fields["beach"]
    ports = np.nonzero(world.fields["port"])
    ocean_beach = _ocean_beach(world)
    lake_beach = beach & ~ocean_beach

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    ax = axes[0, 0]
    im = ax.imshow(elev.T, origin="lower", cmap="terrain",
                   interpolation="bilinear", vmin=-0.5, vmax=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation")
    ax.set_title("eroded elevation (after .erode)")

    ax = axes[0, 1]
    # Overlay water_depth (Blues, transparent on dry land) onto a grayscale terrain.
    ax.imshow(elev.T, origin="lower", cmap="gray",
              interpolation="bilinear", vmin=-0.5, vmax=0.8, alpha=0.6)
    masked_depth = np.where(water, depth, np.nan)
    im = ax.imshow(masked_depth.T, origin="lower", cmap="Blues",
                   interpolation="nearest", vmin=0.0)
    fig.colorbar(im, ax=ax, fraction=0.046, label="water depth")
    ax.set_title(f".flood(sea_level={sea_level}) — oceans + any lakes")

    ax = axes[1, 0]
    ax.imshow(elev.T, origin="lower", cmap="gray",
              interpolation="bilinear", vmin=-0.5, vmax=0.8, alpha=0.5)
    water_overlay = np.where(water, 1.0, np.nan)
    ax.imshow(water_overlay.T, origin="lower", cmap="Blues",
              interpolation="nearest", vmin=0.0, vmax=1.5)
    # Ocean beaches gold (port-eligible), lake beaches magenta (filtered out).
    ox, oy = np.nonzero(ocean_beach)
    lx, ly = np.nonzero(lake_beach)
    ax.scatter(ox, oy, c="gold", s=8, marker="s",
               label=f"ocean beach ({len(ox)})")
    ax.scatter(lx, ly, c="magenta", s=8, marker="s",
               label=f"lake beach ({len(lx)})")
    ax.set_title("beach split: ocean shore (port-eligible) vs lake shore")
    ax.legend(loc="lower right", fontsize=9)

    ax = axes[1, 1]
    im = ax.imshow(elev.T, origin="lower", cmap="terrain",
                   interpolation="bilinear", vmin=-0.5, vmax=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation")
    water_overlay = np.where(water, 1.0, np.nan)
    ax.imshow(water_overlay.T, origin="lower", cmap="Blues",
              interpolation="nearest", vmin=0.0, vmax=1.5, alpha=0.7)
    bx, by = np.nonzero(beach)
    ax.scatter(bx, by, c="gold", s=5, marker="s", label=f"beach ({len(bx)})")
    ax.scatter(ports[0], ports[1], c="red", s=120, edgecolors="black",
               marker="*", linewidths=1.2, label=f"port ({len(ports[0])})")
    ax.set_title("composed: terrain + water + beaches + ports")
    ax.legend(loc="lower right", fontsize=9)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle("ritornello: beaches + ports from .erode() + .flood()", fontsize=14)

    output = out_dir / "demo_coast.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {output}")
    print(
        f"  droplets: {n_droplets}  water cells: {int(water.sum())}  "
        f"beach cells: {int(beach.sum())} "
        f"(ocean={int(ocean_beach.sum())}, lake={int(lake_beach.sum())})  "
        f"ports placed: {len(ports[0])}"
    )
    print(
        f"  max water depth: {depth.max():.3f}  "
        f"land area: {int((~water).sum())} / {water.size} cells"
    )
    return output


if __name__ == "__main__":
    main()
