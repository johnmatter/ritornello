"""Rivers via hydraulic erosion + gradient-descent trace.

Pipeline:
1. fbm noise → elevation
2. .erode(n_droplets=...) → carves valleys, emits `flow` accumulation
3. scatter spring sources on high ground
4. .trace(field="elevation") → rivers descend the carved valleys

The 2×2 figure contrasts the original heightmap with the eroded version,
shows the dendritic flow network erosion produces as a byproduct, and
renders the final composed map with rivers + springs.

Why trace on `elevation` rather than `flow`? Flow is the count of droplets
that visited each cell — high in channels, zero on peaks. Gradient descent
on flow can't start from a spring on a peak (all neighbors are also zero).
But after erosion, the elevation field itself has real carved channels, so
trace-down-elevation naturally hugs them. Flow is rendered separately as
the visible dendritic network — direct evidence that erosion happened.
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

    sea_level = 0.0
    n_springs = 6
    n_droplets = 8_000

    base = World(160, 120, seed=7).field("elevation", noise.fbm(octaves=6, scale=45))
    original_elev = base.fields["elevation"].copy()

    eroded = base.erode(n_droplets=n_droplets).flood(sea_level=sea_level)
    elev = eroded.fields["elevation"]
    flow = eroded.fields["flow"]
    sea_mask = eroded.fields["water"]
    if not sea_mask.any():
        raise RuntimeError("no sea cells — adjust sea_level or seed")

    w = eroded.scatter(
        "spring", n=n_springs, where=lambda _: elev > 0.4
    )
    springs = list(zip(*(c.tolist() for c in np.nonzero(w.fields["spring"]))))
    w = w.trace("river", source=springs, field="elevation")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    ax = axes[0, 0]
    im = ax.imshow(original_elev.T, origin="lower", cmap="terrain",
                   interpolation="bilinear", vmin=-0.5, vmax=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation")
    ax.set_title("original elevation (fbm noise)")

    ax = axes[0, 1]
    im = ax.imshow(elev.T, origin="lower", cmap="terrain",
                   interpolation="bilinear", vmin=-0.5, vmax=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation")
    ax.set_title(f"after .erode(n_droplets={n_droplets})")

    ax = axes[1, 0]
    # Log-scale flow so the dendritic network reads (raw counts are heavy-tailed).
    log_flow = np.log1p(flow)
    im = ax.imshow(log_flow.T, origin="lower", cmap="Blues",
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, label="log(1+flow)")
    ax.set_title("flow accumulation (erosion byproduct)")

    ax = axes[1, 1]
    im = ax.imshow(elev.T, origin="lower", cmap="terrain",
                   interpolation="bilinear", vmin=-0.5, vmax=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation")
    river_pts = np.nonzero(w.fields["river"])
    ax.scatter(river_pts[0], river_pts[1], c="dodgerblue", s=6, marker="s",
               label=f"river ({int(w.fields['river'].sum())} cells)")
    sx, sy = np.nonzero(w.fields["spring"])
    ax.scatter(sx, sy, c="white", s=90, edgecolors="black", marker="*",
               label="spring")
    ax.set_title(".trace(field='elevation') → rivers in carved valleys")
    ax.legend(loc="lower right", fontsize=9)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle("ritornello: rivers via .erode() + .trace()", fontsize=14)

    output = out_dir / "demo_rivers.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {output}")
    print(
        f"  droplets: {n_droplets}  springs: {len(springs)}  "
        f"river cells: {int(w.fields['river'].sum())}  "
        f"sea cells: {int(sea_mask.sum())}"
    )
    print(
        f"  elevation change: max +{(elev - original_elev).max():.3f}, "
        f"min {(elev - original_elev).min():.3f}, "
        f"net {(elev - original_elev).sum():.3f}"
    )
    return output


# Pre-erosion alternative — kept for reference. Builds rivers without
# modifying the terrain, by routing on an elevation-weighted dijkstra cost.
# Use this when terrain mutation is undesirable (e.g. you're stamping onto an
# existing map).
#
# elev = base.fields["elevation"]
# cost = 1.0 + np.clip(elev, 0.0, None) ** 2 * 50.0
# w = (
#     base.field("sea", lambda _: elev < 0.0)
#         .field("cost", lambda _: cost)
#         .dijkstra("dist_to_sea", goals="sea", weights="cost")
#         .scatter("spring", n=6, where=lambda _: elev > 0.4)
# )
# springs = list(zip(*(c.tolist() for c in np.nonzero(w.fields["spring"]))))
# w = w.trace("river", source=springs, field="dist_to_sea")


if __name__ == "__main__":
    main()
