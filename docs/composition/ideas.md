# Compositional recipes — biome & geography ideas

A running list of map features that fall out of the existing chainable operators
without needing new ones. Each entry leans on the "auxiliary fields become
predicates for downstream ops" pattern that `_beach_recipe` in
`demos/demo_coast.py` already exemplifies.

**Workflow:** add new ideas here as we think of them; **remove** an entry once
it ships as a `demos/` script (the demo itself becomes the documentation).

---

## Fjords

Same chain as the coast demo, different parameters. `.erode()` with many
droplets carves narrow steep valleys; raise `sea_level` so the ocean invades
them. Sediment is sparse on the steep walls → the existing beach recipe fires
almost nowhere, which *is* the fjord aesthetic.

```python
World(W, H).field("elevation", noise.fbm(octaves=7, scale=30))
  .erode(n_droplets=40_000).flood(sea_level=0.15)
```

No new operator — just push the existing knobs.

---

## Cenotes / lake-chain rivers via interior basins

`.flood(sea_level=None)` is pit-fill only — every closed basin becomes its own
water blob. Run `scipy.ndimage.label` on `water & ~ocean` to give each lake a
Region, then iterate per-lake:

```python
... .erode().flood(sea_level=0.0).field("lakes", _label_interior_basins)
    .foreach(region="lakes").scatter("shrine", n=1)
```

One shrine per lake, automatically — the per-leaf dispatch in `ForeachScope`
does the work.

---

## Deltas via repeated erode/flood cycles

The TODO note in `src/ritornello/world.py` (inside `.flood()`) flags this:
sediment from `.erode()` accumulates (per the aux-field rule), so chaining

```python
.erode(n_droplets=5_000).flood(sea_level=0).erode(n_droplets=5_000).flood(sea_level=0)
```

lets each cycle deposit alluvium just below the previous waterline, raising
the bed, and the next flood backs up over it. Distributary fans emerge for
free once erosion learns to dump remaining sediment into `water=True` cells
(the existing TODO).

---

## Hierarchical dungeon-in-overworld

The `RegionTree` already supports it; the operator surface doesn't need to
know. Generate an archipelago, then drill into one island:

```python
.voronoi("isles", n_cells=12)
.where(elev > 0).field("terrain", _land_to_grass)
.everywhere()
.where(region="isle_7").bsp(min_size=10).rooms().connect()
```

A BSP dungeon literally lives *inside* one cell of the overworld — same field
stack, same coordinates. A downstream consumer doesn't have to know the
difference.

---

## Jux-mirrored bioregions

`.jux(fn, axis="x")` was designed for symmetric op pairs but composes naturally
with bias functions. Run erosion identically on both halves, then post-shift
one side warmer/wetter:

```python
.jux(lambda w: w.field("elevation", lambda w: w.fields["elevation"] + 0.25), axis="x")
.erode().flood(sea_level=0)
```

Same seed, same droplet count — one continent ends up half-submerged and
tropical, the other an arid plateau. Useful for "two-kingdoms-divided-by-a-strait"
stock maps.

---

## Wind shadow / leeward deserts

Directional version of the climate-bands recipe above. Pick peaks (`scatter` on `elevation > τ`), then use
`.trace` *forward* in a wind direction to paint the leeward shadow band. A
weighted `.dijkstra` from peaks with anisotropic cost (cheaper downwind)
approximates the same. Combine with the climate-band biome lookup so the
leeward face of every range becomes a rain-shadow desert without any new
operator.

---

## The thread

The library doesn't need a `biome()`, `delta()`, or `plate()` op. Each entry
above is a Region partition + a Dijkstra + a numpy lambda over the field
stack. Adding ops would actually *reduce* expressiveness — the
compositionality *is* the feature.
