"""Organic continents via iterated voronoi refinement + orogenic plates.

Pipeline:
1. L0 .voronoi(coarse) → assign each megacell ocean or continent by a biased
   Bernoulli (mostly ocean). Continents emerge where adjacent L0 cells are
   both land — connectivity falls out of the Voronoi adjacency graph for free.
2. L1 .voronoi(finer) over the whole domain. For each L1 cell, flip its
   pixels to land with probability equal to its current local land fraction.
   L1 cells deep in land/ocean don't move (frac ~ 0 or 1); L1 cells
   straddling the L0 coast flip independently, producing bumps at the L1
   scale. The refinement is implicitly localized to the coastal band.
3. L2 .voronoi(even finer) → same refinement at a finer scale. Coastline now
   carries roughness at three nested scales (L0 polygon edges, L1 bumps,
   L2 fine bumps).
4. Independently: .voronoi(plates) + stochastic edge thinning + .dijkstra()
   from the surviving boundaries. Only ~active_edge_fraction of the
   plate-adjacency edges fire as ridges (convergent boundaries); the rest
   are passive (transform / divergent) and produce no uplift, so the polygon
   structure of the Voronoi diagram doesn't read through as a complete cage
   of mountains. Plate distance is then fed into a domain-warped +
   amplitude-modulated uplift kernel (see _elevation): FBM displaces the
   (x,y) lookup so ridge crests curve away from the literal Voronoi edges,
   and a second FBM modulates peak height along the ridge length so we get
   peaks and saddle passes instead of a uniform wall. Uplift is then
   weighted by local continentality so mid-ocean ridges stay submerged and
   convergent continents get the full Himalayan height.
5. Elevation = baseline (from refined land mask) + warped/modulated uplift
   + fbm detail.
6. .where(elevation > 0).erode().field(+post_detail).everywhere().flood() →
   erosion runs only above sea level (droplets in water are wasted), then a
   fine-scale FBM gets added back on land so the diffusion of erosion
   doesn't leave the terrain glassy-smooth (the .where() mask is still
   active, so the masked merge restricts the addition to pre-erosion land);
   flood then defines the actual coast at sea_level and lets the new crags
   carve small endorheic pockets.

Why not literally `.where(coastal_band).voronoi(...)`? The 2b rule:
partition ops like .voronoi require a NAMED region scope, not a
bare-mask scope, because they graft new child Regions under it. Two clean
workarounds — manually graft the band as a Region (private-API tree
surgery), or lift the 2b rule for voronoi (library change). The
flip-by-fraction trick gets us the same multi-scale coastline without
either, because the refinement is *automatically* concentrated where the
local land fraction is uncertain — i.e. on the coast.

The 2×2 figure walks through the improvement: L0 megacells (the blocky
starting point), refined land mask (L0→L1→L2), pre-erosion elevation with
plate joints, and the final eroded + flooded composed world.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from ritornello import World, noise


def _plate_boundary(labels: np.ndarray) -> np.ndarray:
    """Cells whose 4-neighborhood touches a different label.

    OR together four shifted not-equals. The grid edge is intentionally not
    a boundary — the unique label run-out at the world border would otherwise
    grow uplift rings around the whole frame.
    """
    b = np.zeros(labels.shape, dtype=bool)
    diff_x = labels[:-1, :] != labels[1:, :]
    b[:-1, :] |= diff_x
    b[1:, :] |= diff_x
    diff_y = labels[:, :-1] != labels[:, 1:]
    b[:, :-1] |= diff_y
    b[:, 1:] |= diff_y
    return b


def _active_boundary(labels: np.ndarray, p_active: float,
                     rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """Boundary cells on a stochastically-selected subset of plate-pair edges.

    Each unordered pair (a, b) of adjacent plate labels is one "edge" in the
    plate adjacency graph. We pick ~p_active of those edges as active
    (convergent → mountain) and discard the rest (transform → no ridge).
    Thinning at the pair level keeps each chosen ridge continuous; per-cell
    thinning would speckle gaps into otherwise-coherent ranges.
    """
    n = int(labels.max()) + 1
    a_x = np.minimum(labels[:-1, :], labels[1:, :]).astype(np.int64)
    b_x = np.maximum(labels[:-1, :], labels[1:, :]).astype(np.int64)
    diff_x = a_x != b_x
    eid_x = a_x * n + b_x
    a_y = np.minimum(labels[:, :-1], labels[:, 1:]).astype(np.int64)
    b_y = np.maximum(labels[:, :-1], labels[:, 1:]).astype(np.int64)
    diff_y = a_y != b_y
    eid_y = a_y * n + b_y
    all_edges = np.unique(np.concatenate([eid_x[diff_x], eid_y[diff_y]]))
    n_total = len(all_edges)
    n_active = max(1, int(round(n_total * p_active)))
    active = rng.choice(all_edges, size=n_active, replace=False)
    keep_x = diff_x & np.isin(eid_x, active)
    keep_y = diff_y & np.isin(eid_y, active)
    out = np.zeros(labels.shape, dtype=bool)
    out[:-1, :] |= keep_x
    out[1:, :] |= keep_x
    out[:, :-1] |= keep_y
    out[:, 1:] |= keep_y
    return out, n_active, n_total


def _refine_land(land: np.ndarray, labels: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """For each voronoi cell, flip all its pixels to land with probability
    equal to the cell's current local land fraction.

    Vectorized via np.bincount: O(W*H + n_cells) instead of an n_cells-long
    Python loop. The flip-by-fraction rule has the property that cells deep
    in land/ocean are stable (frac ~ 0 or 1, almost always preserve their
    label) while cells straddling the coastline flip independently. Whole-
    cell flips at the voronoi scale produce coherent bumps; per-pixel
    flipping would speckle the result instead.
    """
    valid = labels >= 0
    if not valid.any():
        return land.copy()
    n = int(labels[valid].max()) + 1
    idx = labels[valid].astype(np.int64)
    total = np.bincount(idx, minlength=n).astype(np.float64)
    land_per_cell = np.bincount(
        idx, weights=land[valid].astype(np.float64), minlength=n
    )
    frac = np.where(total > 0, land_per_cell / np.maximum(total, 1.0), 0.0)
    flips = rng.uniform(size=n) < frac
    new_land = land.copy()
    new_land[valid] = flips[idx]
    return new_land


def main() -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    W, H = 240, 180
    seed = 2

    # Multi-scale continental layout.
    n_l0 = 9
    n_l1 = 140
    n_l2 = 500
    relax_l0, relax_l1, relax_l2 = 4, 3, 2
    n_land_l0 = 3  # exactly 3 land megacells out of 9 — fixed for stable framing

    # Tectonic plates (independent system, finer than the original demo's 12).
    n_plates = 24
    relax_plates = 3
    # Taller, narrower ridges than the polygon-edge version — domain warping
    # makes the crest wander off the literal Voronoi line, so we can afford
    # to make it sharper without the geometry looking stamped.
    uplift_amplitude = 1.0
    uplift_falloff = 5.5
    warp_amplitude = 10.0     # cells of (x,y) displacement applied to plate_dist
    modulation_floor = 0.3    # passes drop to 30% amplitude; peaks reach 100%
    active_edge_fraction = 0.55  # percent of plate-pair edges fire as ridges; rest are passive
    detail_amplitude = 0.10
    # Fine-scale "turbulence" added back to land *after* erosion: the droplet
    # sim diffuses anything at scale ≳ 15, so without this the eroded land
    # reads uniformly soft. abs(fbm) is upward-only (no negative lobes that
    # would push low-lying coast below sea level) and the zero-crossings of
    # the underlying fbm become sharp creases — the crag aesthetic.
    post_detail_amplitude = 0.08
    post_detail_scale = 6
    post_detail_octaves = 4
    continentality_kernel = 25

    n_droplets = 25_000
    sea_level = 0.0

    world = World(W, H, seed=seed)

    # L0: coarse megacells, land/ocean classification by biased Bernoulli.
    world = world.voronoi("L0", n_cells=n_l0, relax=relax_l0)
    L0 = world.fields["L0"]
    rng_l0 = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(2001,))
    )
    # Bias land seeds toward interior cells: compute each L0 cell's centroid
    # and weight by distance from the nearest grid edge. Cells near the border
    # are less likely to be picked, so continents tend to sit in the middle
    # of the world instead of hugging the frame.
    centroids = np.array([
        [np.mean(np.where(L0 == k)[0]), np.mean(np.where(L0 == k)[1])]
        for k in range(n_l0)
    ])
    edge_dist = np.minimum.reduce([
        centroids[:, 0], W - centroids[:, 0],
        centroids[:, 1], H - centroids[:, 1],
    ])
    weights = edge_dist ** 2  # quadratic interior bias
    weights /= weights.sum()
    land_indices = rng_l0.choice(
        n_l0, size=n_land_l0, replace=False, p=weights
    )
    is_land_l0 = np.zeros(n_l0, dtype=bool)
    is_land_l0[land_indices] = True
    land = is_land_l0[L0]
    land_l0_snapshot = land.copy()

    # L1: finer subdivision, flip-by-fraction refinement.
    world = world.voronoi("L1", n_cells=n_l1, relax=relax_l1)
    L1 = world.fields["L1"]
    rng_l1 = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(2002,))
    )
    land = _refine_land(land, L1, rng_l1)

    # L2: finest subdivision, refinement again.
    world = world.voronoi("L2", n_cells=n_l2, relax=relax_l2)
    L2 = world.fields["L2"]
    rng_l2 = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(2003,))
    )
    land = _refine_land(land, L2, rng_l2)

    # Baseline elevation from the refined land mask. Box-blur gives
    # continentality (high deep in land, low deep in ocean, intermediate at
    # the coast); this scales the orogenic uplift kernel so mid-ocean ridges
    # stay submerged and convergent continents get the full Himalayan height.
    baseline = np.where(land, 0.12, -0.45)
    continentality = uniform_filter(
        baseline.astype(np.float64), size=continentality_kernel
    )
    uplift_scale = np.clip(continentality + 0.5, 0.1, 1.0)

    # Tectonic plates — a separate voronoi system overlaid on the land mask.
    world = world.voronoi("plates", n_cells=n_plates, relax=relax_plates)
    plates = world.fields["plates"]
    rng_edges = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(4001,))
    )
    boundary, n_active_edges, n_total_edges = _active_boundary(
        plates, active_edge_fraction, rng_edges
    )
    world = (
        world
        .field("boundary", lambda _: boundary)
        .dijkstra("plate_dist", goals="boundary")
    )

    # Four independent FBM channels live in this demo (warp_x, warp_y,
    # ridge_modulate, post_detail). Each call to noise.fbm()(world) derives
    # its RNG from SeedSequence(seed, spawn_key=(world.spawn_counter,)), so
    # passing the same `world` to all four would give them the same substream
    # and produce identical noise. seed_offset= shifts the OpenSimplex seeds
    # inside the sampler, giving each channel an independent substream.
    warp_x = noise.fbm(octaves=4, scale=22, seed_offset=202)(world)
    warp_y = noise.fbm(octaves=4, scale=22, seed_offset=203)(world)
    ridge_modulate = noise.fbm(octaves=4, scale=35, seed_offset=301)(world)
    post_detail = np.abs(
        noise.fbm(octaves=post_detail_octaves, scale=post_detail_scale,
                  seed_offset=501)(world)
    ) * post_detail_amplitude
    xx, yy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    warp_coords = [xx + warp_x * warp_amplitude,
                   yy + warp_y * warp_amplitude]

    def _elevation(world: World) -> np.ndarray:
        d = world.fields["plate_dist"]
        # Domain warp: sample plate_dist at FBM-displaced coordinates so the
        # exponential ridge kernel sees a curved centerline instead of the
        # straight Voronoi edge. order=1 bilinear; mode="nearest" handles
        # warp samples that land outside the grid.
        warped = map_coordinates(d, warp_coords, order=1, mode="nearest")
        # Lengthwise modulation: peaks (mod=1) and saddle passes (mod=floor)
        # alternate along the ridge instead of a uniform wall.
        mod = modulation_floor + (1 - modulation_floor) * np.clip(
            0.5 + 0.5 * ridge_modulate, 0.0, 1.0
        )
        uplift = (uplift_amplitude * np.exp(-warped / uplift_falloff)
                  * mod * uplift_scale)
        detail = noise.fbm(octaves=5, scale=20)(world) * detail_amplitude
        return baseline + uplift + detail

    composed = world.field("elevation", _elevation)
    pre_erosion = composed.fields["elevation"].copy()

    # Erode only above sea level: water-already cells are wasted droplet
    # spawn points, and .erode() honors .where() (mask edge = die boundary).
    # Then add fine-scale FBM back on land (mask still active → masked merge
    # restricts to pre-erosion land), then flood — small hills can spawn
    # endorheic pockets and rough up the coastline.
    final = (
        composed
        .where(lambda w: w.fields["elevation"] > 0)
        .erode(n_droplets=n_droplets)
        .field("elevation", lambda w: w.fields["elevation"] + post_detail)
        .everywhere()
        .flood(sea_level=sea_level)
    )
    elev = final.fields["elevation"]
    water = final.fields["water"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    # 1. L0 megacells, the blocky starting point.
    ax = axes[0, 0]
    blocky = np.where(land_l0_snapshot, 0.25, -0.35)
    ax.imshow(blocky.T, origin="lower", cmap="terrain",
              interpolation="nearest", vmin=-0.5, vmax=0.7)
    L0_boundary = _plate_boundary(L0)
    bx, by = np.nonzero(L0_boundary)
    ax.scatter(bx, by, c="black", s=1.5, marker="s")
    ax.set_title(
        f"L0: .voronoi(n_cells={n_l0}) — "
        f"{is_land_l0.sum()} land / {(~is_land_l0).sum()} ocean megacells"
    )

    # 2. After L0 → L1 → L2 refinement: same land area, fractal-ish coast.
    ax = axes[0, 1]
    refined = np.where(land, 0.25, -0.35)
    ax.imshow(refined.T, origin="lower", cmap="terrain",
              interpolation="nearest", vmin=-0.5, vmax=0.7)
    L2_boundary = _plate_boundary(L2)
    bx2, by2 = np.nonzero(L2_boundary)
    ax.scatter(bx2[::2], by2[::2], c="black", s=0.4, marker="s", alpha=0.35)
    ax.set_title(
        f"L1 (n={n_l1}) → L2 (n={n_l2}) flip-by-fraction refinement"
    )

    # Hillshade panels 3 + 4: warped/modulated ridges only read when the
    # terrain is lit from a sun angle. Flat color shading hides the wandering
    # crest the warp creates. Shared colorbar mappable since ls.shade returns
    # an RGBA array that imshow can't auto-map.
    ls = LightSource(azdeg=315, altdeg=40)
    vmin, vmax = -0.5, 1.0
    sm = cm.ScalarMappable(cmap=plt.cm.terrain, norm=Normalize(vmin=vmin, vmax=vmax))

    # 3. Synthesized elevation pre-erosion, with plate joints overlaid.
    ax = axes[1, 0]
    shaded_pre = ls.shade(pre_erosion.T, cmap=plt.cm.terrain,
                          vmin=vmin, vmax=vmax,
                          vert_exag=80, blend_mode="soft")
    ax.imshow(shaded_pre, origin="lower", interpolation="bilinear")
    fig.colorbar(sm, ax=ax, fraction=0.046, label="elevation")
    pbx, pby = np.nonzero(boundary)
    ax.scatter(pbx[::3], pby[::3], c="red", s=2, marker="s", alpha=0.6,
               label="plate joint")
    ax.set_title(
        f"baseline + warped/modulated uplift "
        f"(n_plates={n_plates}, {n_active_edges}/{n_total_edges} edges active) + detail"
    )
    ax.legend(loc="lower right", fontsize=9)

    # 4. Final composed: eroded + flooded.
    ax = axes[1, 1]
    shaded_final = ls.shade(elev.T, cmap=plt.cm.terrain,
                            vmin=vmin, vmax=vmax,
                            vert_exag=80, blend_mode="soft")
    ax.imshow(shaded_final, origin="lower", interpolation="bilinear")
    fig.colorbar(sm, ax=ax, fraction=0.046, label="elevation")
    water_overlay = np.where(water, 1.0, np.nan)
    ax.imshow(water_overlay.T, origin="lower", cmap="Blues",
              interpolation="nearest", vmin=0.0, vmax=1.5, alpha=0.45)
    ax.set_title("after .erode().flood() — organic continents in open ocean")

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        "ritornello: organic continents via iterated .voronoi() refinement + plates",
        fontsize=14,
    )

    output = out_dir / "demo_plates.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    land_pix = int((~water).sum())
    total = water.size
    print(f"wrote {output}")
    print(
        f"  L0: {n_l0} ({is_land_l0.sum()} land megacells)  "
        f"L1 cells: {n_l1}  L2 cells: {n_l2}"
    )
    print(
        f"  plates: {n_plates}  edges: {n_active_edges}/{n_total_edges} active "
        f"(p={active_edge_fraction:.2f})  boundary cells: {int(boundary.sum())}  "
        f"droplets: {n_droplets}"
    )
    print(
        f"  land: {land_pix} / {total} cells ({100*land_pix/total:.1f}%)  "
        f"max elev: {elev.max():.3f}  min elev: {elev.min():.3f}"
    )
    return output


if __name__ == "__main__":
    main()
