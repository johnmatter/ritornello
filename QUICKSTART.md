# ritornello — quickstart

A fluent Python library for procedural map generation. A `World` is a stack of
named scalar fields over a shared spatial domain plus a hierarchical Region
tree; every chained method returns a new immutable `World`. Dungeons and
overworlds share the same vocabulary.

Inspirations: [coldtype](https://coldtype.xyz/) (chained `Rect` algebra),
[strudel](https://strudel.cc/) (composable pattern operators), Deleuze &
Guattari's *ritornello* (the refrain — territory constituted out of chaos
through rhythmic repetition), and Brogue's Dijkstra-maps tradition.

See [`ritornello-design.md`](./ritornello-design.md) for the full design intent.

## Install (development)

```bash
git clone <this repo>
cd ritornello
uv sync                 # creates .venv, installs deps
uv run pytest           # 152 tests should pass
```

## Hello world

The shortest meaningful chain:

```python
from ritornello import World, noise

world = (
    World(64, 64, seed=1)
      .field("elevation", noise.fbm(octaves=4, scale=20))
      .dijkstra("dist_from_center", goals=[(32, 32)])
)

world.render(field="elevation")   # opens a matplotlib window
```

Three things to notice:

1. `World(...)` is immutable. Every method returns a new `World`, never mutates
   the previous one. Bind intermediate steps to names if you want them.
2. `noise.fbm(...)` is a *generator* — a callable `(world) -> ndarray`. Pass it
   to `.field()`, which calls it against the current world to build the array.
3. `.dijkstra()` is a first-class field op, not a one-off utility. The result
   is just another named field; you can multiply, threshold, or sum Dijkstra
   maps with ordinary numpy arithmetic (Brian Walker's classic trick).

## A dungeon

```python
import numpy as np
from ritornello import World

world = (
    World(80, 50, seed=7)
      .fill("wall")
      .bsp(min_size=8)                              # partition into Regions
      .rooms()                                       # carve floor inside each leaf
      .connect(corridor="dogleg")                    # add corridors
      .field("walkable", lambda w: np.where(w.fields["terrain"] == "floor", 1.0, np.inf))
      .dijkstra("dist_from_spawn", goals=[(5, 5)], weights="walkable")
      .scatter("monster", n=15, where=lambda w: (
          (w.fields["terrain"] == "floor")
          & (w.fields["dist_from_spawn"] > 10)
          & np.isfinite(w.fields["dist_from_spawn"])
      ))
)
```

The full demo (with rendering, spawn/exit placement, and the actual mapped
output) lives in [`demos/demo_dungeon.py`](./demos/demo_dungeon.py). Run it:

```bash
uv run python demos/demo_dungeon.py
# wrote demo_output/demo_dungeon.png
```

## An overworld — same vocabulary

```python
from ritornello import World, noise

world = (
    World(128, 96, seed=42)
      .field("elevation", noise.fbm(octaves=6, scale=40))
      .field("moisture",  noise.fbm(octaves=4, scale=30, seed_offset=1))
      .voronoi("regions", n_cells=12, relax=2)           # Lloyd-relaxed partition
      .where(region="world/voronoi/0")                   # scope to one cell
          .field("elevation",
                 lambda w: w.fields["elevation"] * 1.6 + 0.5)  # ...make it a mountain
      .everywhere()                                      # pop scope back to whole map
      .scatter("settlement", n=8, where=lambda w: (
          (w.fields["elevation"] < 0.1) & (w.fields["moisture"] < 0.0)
      ))
)
```

Full version at [`demos/demo_overworld.py`](./demos/demo_overworld.py):

```bash
uv run python demos/demo_overworld.py
# wrote demo_output/demo_overworld.png
```

That **the dungeon and overworld scripts share the same vocabulary** —
`.field()`, `.where()`, `.dijkstra()`, `.scatter()`, just different
generators and predicates — is the entire point of the library.

## The mental model

| Concept       | What it is                                        | Examples                                    |
|---------------|---------------------------------------------------|---------------------------------------------|
| `World`       | Immutable container of fields + regions + RNG     | `World(W, H, seed=...)`                     |
| Field         | Named `ndarray` of shape `(W, H)`                 | `elevation`, `moisture`, `dist_from_spawn`  |
| Region tree   | Hierarchical partition of the domain              | BSP leaves; Voronoi cells; the root         |
| Generator     | Callable `(world) -> ndarray` building a field    | `noise.fbm(...)`, `lambda w: ...`           |
| `.where(...)` | Sticky scope; subsequent ops apply only in-mask   | `.where(region="forest").fill("tree")`      |
| `.everywhere()` | Pop scope; resume operating on the whole domain | `.where(R).field(...).everywhere().scatter(...)` |
| `.foreach(...)` | Per-leaf iteration; the op runs once per leaf   | `.foreach(region="continents").scatter("city", n=5)` |

## What's in v0

- **Worlds & fields**: `World`, `.field()`, `.fill()`, `.sample()`
- **Noise**: `noise.fbm()`, `noise.const()` (opensimplex-backed)
- **Partitions**: `.bsp(min_size)`, `.voronoi(n_cells, relax)`
- **Dungeon ops**: `.rooms()`, `.connect(corridor=...)`
- **Distance fields**: `.dijkstra(name, goals=..., weights=...)` paired with
  `.trace(name, source=..., field=...)` — gradient-descent paths on any scalar
  field
- **Erosion**: `.erode(field="elevation", n_droplets=...)` — hydraulic
  droplet simulation that carves the heightmap and emits `flow` (dendritic
  river network) and `sediment` (per-cell net deposit) as byproducts.
  Compose with `.trace()` for rivers — see `demos/demo_rivers.py`
- **Flood fill**: `.flood(field="elevation", sea_level=0.0)` — Priority-Flood
  basin filling that emits `water` (bool) and `water_depth` (float). One pass
  produces oceans (cells below `sea_level`) and inland lakes (closed pits) in
  the same field. Pass `sea_level=None` for pit-fill only. Compose with
  `.erode()`'s `sediment` field for beach derivation — see `demos/demo_coast.py`
- **Scoping**: `.where(predicate | region= | mask)` (sticky mask scope),
  `.foreach(region=...)` (per-leaf iteration), `.everywhere()` (pop scope)
- **Combinators**: `.jux(fn, axis=...)` — bisect scope along an axis, run op
  on one half, op-then-`fn` on the other (composes with `.foreach`)
- **Point placement**: `.scatter(layer, n, where=...)` — uniform in scope, or
  per-leaf when inside `.foreach(region=...)`
- **Render**: `.render(backend="matplotlib", field=..., regions=...)`

## What's *not* in v0 (yet)

- Hot reload, `.cellular()`
- Strudel-style `.every` combinator
- Constraint layer (`.require(...)` with backtracking)
- Vector and tensor fields, 3D worlds, WFC
- Exports to Tiled TMX / ASCII / JSON

See the "Future / stretch goals" section of
[`ritornello-design.md`](./ritornello-design.md) for the roadmap.

## Where to look next

- [`ritornello-design.md`](./ritornello-design.md) — the design doc; reads as
  the conceptual pitch and the decision log.
- [`demos/`](./demos/) — runnable end-to-end demonstrations.
- [`tests/`](./tests/) — the API behavior is fully specified in 152 tests.
  Reading them is the fastest way to learn what each operator does.
