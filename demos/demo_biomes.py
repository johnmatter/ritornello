"""Humidity-driven biomes + dry-region lake evaporation.

Pipeline:
1. FBM elevation → .erode() → abs-FBM crag detail on land → .flood() — the
   standard base, which leaves every micro-basin holding water (the uniform
   "lake speckle" we want to break up).
2. Derive humidity = coast_weight · exp(-coast_dist / falloff)
   + fbm_weight · large-scale fbm. The coast-decay term is computed via
   .dijkstra(goals="water"), giving the classic continentality effect (wet
   margins, dry interiors). The fbm term adds regional variation so dry
   bands aren't just "anything far from water".
3. Connected-components label the post-flood water. The component that
   touches the grid boundary is "ocean" (always kept). Interior components
   are "lakes"; we evaporate those whose mean humidity falls below
   dryness_threshold — the water mask is cleared in place, the elevation
   underneath isn't modified, so an evaporated lake reads as a dry
   depression / playa.
4. Classify each cell into a biome by (water?, elevation, humidity):
   ocean / lake / alpine / temperate / scrub / desert.

This realizes the "Climate bands as pure derived fields" recipe from
docs/composition/ideas.md — no new operators, just numpy lambdas over the
existing field stack and one connected-component pass.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
import numpy as np
from scipy.ndimage import label

from ritornello import World, noise


# Order matches biome ids 0..5 — keep contiguous so a small ListedColormap
# works cleanly. Ordering is rough sea→summit so the legend reads as a
# gradient.
BIOMES: list[tuple[str, str]] = [
    ("ocean",     "#1f4e79"),
    ("lake",      "#4a90c2"),
    ("desert",    "#e0c285"),
    ("scrub",     "#b5a356"),
    ("temperate", "#3a7d3a"),
    ("alpine",    "#bdbdbd"),
]


def _ocean_mask(water: np.ndarray) -> np.ndarray:
    """Water cells in any connected component that touches the grid edge."""
    if not water.any():
        return np.zeros_like(water)
    labels, _ = label(water)
    boundary = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
    ]))
    boundary = boundary[boundary > 0]
    return np.isin(labels, boundary) & water


def _evaporate_dry_lakes(
    water: np.ndarray, humidity: np.ndarray, threshold: float
) -> np.ndarray:
    """Drop water cells in interior basins whose mean humidity < threshold.

    Ocean-connected components are always kept (we only evaporate inland
    lakes — the sea doesn't dry up). Within each interior component, we use
    the *component-mean* humidity rather than per-cell, so a lake is
    treated as either kept or removed wholesale instead of getting Swiss-
    cheesed.
    """
    if not water.any():
        return water.copy()
    labels, n = label(water)
    boundary = set(np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
    ]).tolist())) - {0}
    out = water.copy()
    for k in range(1, n + 1):
        if k in boundary:
            continue
        comp = labels == k
        if humidity[comp].mean() < threshold:
            out[comp] = False
    return out


def _classify_biome(
    elev: np.ndarray, humidity: np.ndarray,
    water: np.ndarray, ocean: np.ndarray,
    alpine_elev: float, temperate_humid: float, scrub_humid: float,
) -> np.ndarray:
    out = np.full(elev.shape, -1, dtype=np.int8)
    out[ocean] = 0
    out[water & ~ocean] = 1
    land = ~water
    alpine = land & (elev > alpine_elev)
    out[alpine] = 5
    rest = land & ~alpine
    out[rest & (humidity < scrub_humid)] = 2                          # desert
    out[rest & (humidity >= scrub_humid) & (humidity < temperate_humid)] = 3  # scrub
    out[rest & (humidity >= temperate_humid)] = 4                     # temperate
    return out


def main() -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    W, H = 240, 180
    seed = 7

    # Base elevation knobs — same shape as the simpler demos.
    elev_octaves = 6
    elev_scale = 45
    n_droplets = 20_000
    sea_level = 0.0
    # abs-FBM crag detail (post-erosion) to ensure plenty of micro-basins,
    # so the evaporation step has something to clean up.
    post_detail_amplitude = 0.08
    post_detail_scale = 6
    post_detail_octaves = 4

    # Humidity knobs.
    humidity_scale = 60
    humidity_octaves = 4
    coast_falloff = 15.0    # exp decay length in cells from ocean
    coast_weight = 0.60
    fbm_weight = 0.40
    dryness_threshold = 0.50  # interior lakes with mean humidity < this evaporate

    # Biome thresholds.
    alpine_elev = 0.45
    temperate_humid = 0.60
    scrub_humid = 0.30

    # Step 1: standard base. FBM → erode-on-land → add crag detail → flood.
    base = World(W, H, seed=seed).field(
        "elevation", noise.fbm(octaves=elev_octaves, scale=elev_scale)
    )
    # Two independent FBM channels live in this demo (post_detail here,
    # humid_fbm below). If both pulled from the same world they'd derive
    # their RNG from the same SeedSequence(seed, spawn_key=(world.spawn_counter,))
    # and produce identical noise. seed_offset= shifts the OpenSimplex seeds
    # inside the sampler, giving each channel an independent substream
    # without needing a throwaway World per channel.
    post_detail = np.abs(
        noise.fbm(octaves=post_detail_octaves, scale=post_detail_scale,
                  seed_offset=501)(base)
    ) * post_detail_amplitude
    flooded = (
        base
        .where(lambda w: w.fields["elevation"] > sea_level)
        .erode(n_droplets=n_droplets)
        .field("elevation", lambda w: w.fields["elevation"] + post_detail)
        .everywhere()
        .flood(sea_level=sea_level)
    )
    elev = flooded.fields["elevation"]
    pre_water = flooded.fields["water"].copy()
    if not pre_water.any():
        raise RuntimeError("no water — adjust sea_level or seed")

    # Step 2: humidity.
    # Coast distance must be measured from OCEAN only — if we used all water
    # (including lakes), every interior lake would set its own coast_dist=0,
    # inflate its local humidity, and exempt itself from evaporation.
    pre_ocean = _ocean_mask(pre_water)
    flooded = flooded.field("ocean", lambda _: pre_ocean)
    coast_dist = flooded.dijkstra(
        "coast_dist", goals="ocean"
    ).fields["coast_dist"]
    coast_dist = np.minimum(coast_dist, coast_falloff * 4)  # cap before exp underflow
    coast_bias = np.exp(-coast_dist / coast_falloff)
    humid_fbm = noise.fbm(octaves=humidity_octaves, scale=humidity_scale,
                          seed_offset=600)(base)
    humid_fbm = np.clip(0.5 + 0.5 * humid_fbm, 0.0, 1.0)
    humidity = np.clip(
        coast_weight * coast_bias + fbm_weight * humid_fbm, 0.0, 1.0
    )
    # Deliberately NOT overriding humidity at water cells — humidity is a
    # property of *location*, and a dry-climate lake should read with its
    # surrounding region's low humidity (which is what lets the evaporation
    # threshold cull it).

    # Step 3: evaporate dry-zone interior lakes.
    post_water = _evaporate_dry_lakes(pre_water, humidity, dryness_threshold)
    ocean = _ocean_mask(post_water)

    # Step 4: biome classification.
    biome = _classify_biome(
        elev, humidity, post_water, ocean,
        alpine_elev=alpine_elev,
        temperate_humid=temperate_humid,
        scrub_humid=scrub_humid,
    )

    # ---------- render ----------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ls = LightSource(azdeg=315, altdeg=40)
    elev_vmin, elev_vmax = -0.5, 0.7
    shaded = ls.shade(elev.T, cmap=plt.cm.terrain,
                      vmin=elev_vmin, vmax=elev_vmax,
                      vert_exag=80, blend_mode="soft")

    # 1. Pre-evaporation: every micro-basin holds water.
    ax = axes[0, 0]
    ax.imshow(shaded, origin="lower", interpolation="bilinear")
    pre_overlay = np.where(pre_water, 1.0, np.nan)
    ax.imshow(pre_overlay.T, origin="lower", cmap="Blues",
              vmin=0.0, vmax=1.5, alpha=0.55, interpolation="nearest")
    ax.set_title(
        f"pre-evaporation water ({int(pre_water.sum())} cells) — "
        "every micro-basin filled"
    )

    # 2. Humidity field.
    ax = axes[0, 1]
    im = ax.imshow(humidity.T, origin="lower", cmap="BrBG",
                   vmin=0.0, vmax=1.0, interpolation="bilinear")
    fig.colorbar(im, ax=ax, fraction=0.046, label="humidity")
    ax.set_title(
        f"humidity = {coast_weight:.2f}·exp(-coast/{coast_falloff:.0f}) "
        f"+ {fbm_weight:.2f}·fbm"
    )

    # 3. Post-evaporation: dry-region lakes gone.
    ax = axes[1, 0]
    ax.imshow(shaded, origin="lower", interpolation="bilinear")
    post_overlay = np.where(post_water, 1.0, np.nan)
    ax.imshow(post_overlay.T, origin="lower", cmap="Blues",
              vmin=0.0, vmax=1.5, alpha=0.55, interpolation="nearest")
    n_evap = int(pre_water.sum() - post_water.sum())
    ax.set_title(
        f"post-evaporation water ({int(post_water.sum())} cells, "
        f"−{n_evap}; threshold={dryness_threshold:.2f})"
    )

    # 4. Biome classification.
    ax = axes[1, 1]
    biome_cmap = ListedColormap([c for _, c in BIOMES])
    norm = BoundaryNorm(np.arange(-0.5, len(BIOMES) + 0.5, 1.0), biome_cmap.N)
    ax.imshow(biome.T, origin="lower", cmap=biome_cmap, norm=norm,
              interpolation="nearest")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in BIOMES]
    labels_text = [name for name, _ in BIOMES]
    ax.legend(handles, labels_text, loc="lower right", fontsize=8,
              framealpha=0.85, ncol=2)
    ax.set_title("biome = f(water, elevation, humidity)")

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        "ritornello: humidity-driven biomes + dry-region lake evaporation",
        fontsize=14,
    )

    output = out_dir / "demo_biomes.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    counts = np.bincount(
        np.clip(biome.ravel(), 0, len(BIOMES) - 1),
        minlength=len(BIOMES),
    )
    print(f"wrote {output}")
    print(
        f"  pre-flood water: {int(pre_water.sum())}  "
        f"post-evap water: {int(post_water.sum())}  "
        f"evaporated: {n_evap}"
    )
    for (name, _), n in zip(BIOMES, counts):
        print(f"  {name:>10}: {int(n):>5}")
    return output


if __name__ == "__main__":
    main()
