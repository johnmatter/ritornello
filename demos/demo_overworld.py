"""Overworld map with elevation + moisture + Voronoi regions, sharing vocabulary
with the dungeon demo. Uses `.where(region=...)` to bump one cell into a mountain.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ritornello import World, noise


def main() -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    w = (
        World(128, 96, seed=42)
        .field("elevation", noise.fbm(octaves=6, scale=40))
        .field("moisture", noise.fbm(octaves=4, scale=30, seed_offset=1))
        .voronoi("regions", n_cells=12, relax=2)
    )

    # Bump one Voronoi cell to be a mountain, demonstrating .where(region=...).
    # `.everywhere()` pops the sticky scope so subsequent ops see the whole map.
    mountain_name = w.regions.root.children[0].name
    w = (
        w.where(region=mountain_name)
        .field("elevation", lambda world: world.fields["elevation"] * 1.6 + 0.5)
        .everywhere()
    )

    # Scatter settlements in low-elevation cells reasonably far from "water".
    is_lowland = w.fields["elevation"] < 0.1
    is_dry = w.fields["moisture"] < 0.0
    w = w.scatter(
        "settlement",
        n=8,
        where=lambda world: is_lowland & is_dry,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, name, cmap in zip(
        axes,
        ("elevation", "moisture", "regions"),
        ("terrain", "BrBG", "tab20"),
    ):
        arr = w.fields[name]
        img = ax.imshow(arr.T, origin="lower", cmap=cmap, interpolation="nearest")
        fig.colorbar(img, ax=ax, fraction=0.046)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    sx, sy = np.nonzero(w.fields["settlement"])
    for ax in axes:
        ax.scatter(sx, sy, c="white", s=30, edgecolors="black", marker="s", label="settlement")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"ritornello: overworld with mountain cell {mountain_name!r}")

    output = out_dir / "demo_overworld.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {output}")
    print(f"  regions: {len(w.regions.root.children)}  mountain cell: {mountain_name}")
    print(f"  settlements: {int(w.fields['settlement'].sum())}")
    return output


if __name__ == "__main__":
    main()
