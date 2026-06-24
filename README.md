# ritornello

A fluent Python library for procedural map and level generation. A `World` is a
stack of named scalar fields over a shared spatial domain plus a hierarchical
region tree; every chained method returns a new **immutable** `World`. Dungeons
and overworlds are generated from the same vocabulary — `.field()`, `.where()`,
`.dijkstra()`, `.scatter()` — just different generators and predicates.

```python
from ritornello import World, noise

world = (
    World(64, 64, seed=1)
      .field("elevation", noise.fbm(octaves=4, scale=20))
      .dijkstra("dist_from_center", goals=[(32, 32)])
)

world.render(field="elevation")   # opens a matplotlib window
```

The name comes from Deleuze & Guattari's *ritornello* — the refrain, a territory
constituted out of chaos through rhythmic repetition. Other inspirations:
[coldtype](https://coldtype.xyz/)'s chained `Rect` algebra,
[strudel](https://strudel.cc/)'s composable pattern operators, and Brogue's
Dijkstra-maps tradition.

## Install

```bash
git clone https://github.com/johnmatter/ritornello
cd ritornello
uv sync                 # creates .venv, installs deps
uv run pytest           # 152 tests
```

## What's in it

- **Worlds & fields** — immutable `World`, `.field()`, `.fill()`, `.sample()`
- **Noise** — `noise.fbm()`, `noise.const()` (opensimplex-backed)
- **Partitions** — `.bsp(min_size)`, `.voronoi(n_cells, relax)` (Lloyd-relaxed)
- **Dungeon ops** — `.rooms()`, `.connect(corridor=...)`
- **Distance fields** — `.dijkstra(goals, weights)` + `.trace()` for
  gradient-descent paths on any scalar field
- **Erosion** — `.erode()` hydraulic droplet simulation (numba-JIT, ~95× over
  pure Python), emitting `flow` (river network) and `sediment` byproducts
- **Hydrology** — `.flood(sea_level)` Priority-Flood basin filling (oceans +
  inland lakes in one pass)
- **Scoping** — `.where()` (sticky mask scope), `.foreach(region=...)`
  (per-leaf iteration), `.everywhere()`
- **Placement & render** — `.scatter(layer, n, where=...)`, `.render()`

Every `World` is **bit-deterministic per seed**.

## Where to look next

- [`QUICKSTART.md`](./QUICKSTART.md) — worked examples (dungeon, overworld,
  rivers, coastlines) and the full operator reference.
- [`ritornello-design.md`](./ritornello-design.md) — the design doc / decision log.
- [`demos/`](./demos/) — runnable end-to-end demonstrations.
- [`tests/`](./tests/) — the API is fully specified in 152 tests; reading them
  is the fastest way to learn what each operator does.

## License

MIT — see [`LICENSE`](./LICENSE).
