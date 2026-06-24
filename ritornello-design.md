# ritornello — Design Handoff

A fluent Python library for procedural map and level generation.

## On the name

*Ritornello* is the Italian musical term (literally "little return") for a recurring passage, and the source of Deleuze & Guattari's *ritournelle* — translated as "refrain" in the standard Massumi English edition of *A Thousand Plateaus* (Plateau 11, "1837: Of the Refrain"), though "ritornello" appears in defensible Anglophone secondary literature where the musical specificity matters.

The conceptual fit:

- D&G use the refrain as the figure for how *territory gets constituted out of chaos through rhythmic repetition* — the bird marking its territory with song, the child humming in the dark, the radio tune that makes a strange room feel like home. The plateau's tripartite structure (point of order extracted from chaos → circle drawn around it → opening outward to a cosmos) maps well onto procedural generation: seed point, partition the domain around it, open up to further generation.
- The library treats a map as the result of applying a sequence of *operators that return* — each chained method returns a `World`, the same shape coming back transformed, which is structurally what a musical ritornello does.
- The musical lineage connects directly to the libraries this draws on: Strudel's pattern-operator vocabulary, Coldtype's chained Rect algebra, the broader live-coding tradition where territorialization-through-repetition is the actual aesthetic.

Don't bikeshed the name. It's chosen, it fits, move on.

## Premise

A Python library for procedural map and level generation in the spirit of [Coldtype](https://coldtype.xyz/) (typesetting via chained `Rect` algebra) and [Strudel](https://strudel.cc/) (live-coded music via composable pattern operators). The dominant existing tools in the roguelike PCG space — [tcod](https://python-tcod.readthedocs.io/), [Urizen](https://vurmux.itch.io/urizen) (abandoned), the [bracket-lib](https://bfnightly.bracketproductions.com/) ecosystem in Rust — are class-based or imperative. None of them treat map generation as a chained expression over a composable algebra. That's the gap.

The mental model: **a map is a stack of scalar (and eventually vector/tensor) fields over a shared spatial domain, plus a hierarchical Region tree that carves the domain into named parts.** Every operation in the chain returns a new `World` containing updated fields and/or regions. Dungeons fall out as a special case where the primary field is binary (wall/floor) and the Region tree is the room graph.

This framing was chosen specifically because it generalizes cleanly:
- **Open-world overworlds:** elevation, moisture, temperature as continuous scalar fields, biomes derived by lookup table, Voronoi-partitioned regions for continents/territories.
- **Closed dungeons:** binary walkability field, BSP-partitioned regions for rooms, connectivity stored on the Region tree as edges.
- **Same vocabulary for both**, which is the proof the abstraction is doing real work.

## Target API shape

```python
(World(512, 512, seed=42)
   .field("elevation", noise.fbm(octaves=6, scale=120))
   .field("moisture",  noise.fbm(octaves=4, scale=80, seed_offset=1))
   .biomes(from_fields=("elevation", "moisture"), table=BIOME_LUT)
   .voronoi("regions", n_cells=24, relax=2)
   .where(region="mountain").field("elevation", lambda f: f * 1.4)
   .rivers(from_field="elevation", sources=8, carve=True)
   .scatter("settlement", n=12,
            where=lambda w: w.biome.isin(["plains","forest"]) & w.dist_to("water") < 8)
   .dijkstra("travel_cost", goals="settlements",
             weights={"mountain": 5, "river": 3})
   .place("dungeon_entrance", at="travel_cost.argmax", in_region="wilderness")
   .render())
```

And the dungeon case, sharing the same vocabulary:

```python
(World(80, 50, seed=7)
   .fill("wall")
   .bsp(min_size=8)                         # partitions into Regions
   .rooms()                                  # carves floor inside each leaf Region
   .connect(corridor="dogleg")               # adds edges to Region graph
   .dijkstra("dist_from_spawn", goals="spawn")
   .place("exit", at="dist_from_spawn.argmax")
   .scatter("monster", n=15, where=lambda w: w["dist_from_spawn"] > 10)
   .render())
```

## Core design decisions

1. **The value flowing through the chain is a `World`** — immutable, copy-on-write. Each method returns a new `World`. Modeled on pandas method chaining rather than mutable-builder patterns.

2. **Fields are the central abstraction.** A `World` holds a dict of named `ndarray`s, all sharing the same `(width, height)` shape. Scalar fields are 2D; the architecture should reserve a trailing dimension for future vector (3D: `(W, H, 2)`) and tensor (4D: `(W, H, 2, 2)`) fields. Even if v0 only does scalars, the shape conventions and field-storage layer should not preclude this.

3. **`Region` is the Coldtype-`Rect`-shaped thing.** A subset of the domain (rectangular, polygonal, or arbitrary mask) with parent/child hierarchy and an adjacency graph. Regions are first-class — `.where(region=...)` scopes subsequent ops, and Region metadata (depth in tree, neighbors, area) is queryable in predicates.

4. **One RNG, seeded once.** `World.rng` is a `numpy.random.Generator` set from the `seed=` argument to the constructor. Stochastic operations call `world.rng.spawn(1)[0]` to derive an independent sub-stream — this means reordering chains shifts which sub-stream each op gets, but each op's internal randomness is stable. (See [NumPy SeedSequence docs](https://numpy.org/doc/stable/reference/random/parallel.html) for the spawning pattern.)

5. **Lazy fields where it matters.** Noise generators should return callables that get sampled on demand, not pre-materialized arrays, so large worlds (4096×4096+) don't blow memory until an op actually needs the values. Materialize at first use, cache thereafter.

6. **`.where(...)` as scope, not filter.** Returns a `WorldView` proxy that applies subsequent ops only inside the predicate. Since Python method chains can't nest, also provide a context-manager form (`with world.where(...) as w:`) as an honest escape hatch.

7. **Hot reload is the iteration loop.** Use [`watchfiles`](https://watchfiles.helpmanual.io/) to watch the script, re-exec in a subprocess on change, render to a window. Same model as Coldtype's `-w` flag. Explicitly **no OSC integration in v0** — scope creep.

## Background reading

### Procedural generation fundamentals
- [Procedural Content Generation in Games](http://pcgbook.com/) — the canonical textbook, free PDF.
- [RogueBasin Articles index](http://www.roguebasin.com/index.php/Articles) — community wiki, the deepest archive of practical PCG technique.
- [Herbert Wolverson's PCG talk notes](https://christianjmills.com/posts/procedural-map-generation-techniques-notes/) — good survey of BSP, cellular automata, drunkard's walk, Brogue-style accretion.
- [A curated roguelike dev resource list](https://github.com/marukrap/RoguelikeDevResources) — exhaustive.

### Dijkstra maps (essential)
- [The Incredible Power of Dijkstra Maps](https://www.roguebasin.com/index.php/The_Incredible_Power_of_Dijkstra_Maps) — Brian Walker (creator of Brogue). The original article. Read this first.
- [Dijkstra Maps Visualized](https://www.roguebasin.com/index.php/Dijkstra_Maps_Visualized) — companion piece with diagrams.
- [bracket-lib's Dijkstra map chapter](https://bfnightly.bracketproductions.com/book/chapter_27.html) — concrete implementation walkthrough in Rust, useful as a reference.

Key insight to internalize: Dijkstra maps **compose**. Sum-of-weighted-Dijkstra-maps gives you autoexplore, autoflee, "stay at ranged distance", treasure-pull-with-monster-push, etc. They should be a first-class scalar field in the API, not a one-off utility — `world.dijkstra("name", goals=...)` adds a named field that subsequent ops can reference.

### Dungeon generation algorithms
- [Bob Nystrom — Rooms and Mazes](https://journal.stuffwithstuff.com/2014/12/21/rooms-and-mazes/) — clean algorithmic write-up, classic dungeon style.
- [Cellular automata caves](http://www.roguebasin.com/index.php/Cellular_Automata_Method_for_Generating_Random_Cave-Like_Levels) — RogueBasin canonical reference.
- [How Brogue's level generation works](https://www.gridsagegames.com/blog/2014/06/procedural-map-generation/) — the accretion approach.
- [AtTheMatinee's dungeon-generation repo](https://github.com/AtTheMatinee/dungeon-generation) — Python reference implementations of 8 common algorithms; useful as a correctness check when porting.

### Open-world / overworld
- [Heightmaps and Voronoi Diagrams](https://www.wayline.io/blog/heightmaps-voronoi-diagrams-game-world-generation) — practical overview of the standard layered approach.
- [Amit Patel's polygonal map generation](https://www-cs-students.stanford.edu/~amitp/game-programming/polygon-map-generation/) — the seminal write-up; Voronoi + biomes + rivers + elevation. Required reading for the open-world side.
- [Red Blob Games on map generation](https://www.redblobgames.com/maps/terrain-from-noise/) — Amit Patel again, on terrain-from-noise. Everything on his site is gold.
- [Procedural Terrain Generation with Voronoi Diagrams](https://squeakyspacebar.github.io/2017/07/12/Procedural-Map-Generation-With-Voronoi-Diagrams.html) — includes plate-tectonic-style elevation, advanced but informative.

### Fluent API design (for the Python implementation itself)
- [Coldtype source](https://github.com/coldtype/coldtype) — particularly the `Rect` and `runon` modules. This is the model for the chained-Rect-algebra feel.
- [Strudel docs](https://strudel.cc/learn/) — for the pattern-operator vocabulary (`jux`, `every`, `mask`, `fast`).
- [Martin Fowler on Fluent Interfaces](https://martinfowler.com/bliki/FluentInterface.html) — the canonical pattern reference.
- [Pandas method chaining patterns](https://tomaugspurger.net/posts/method-chaining/) — Tom Augspurger's writeup; immutable-chain-with-`.pipe()`-escape-hatch is the pattern to crib.

### Useful libraries (don't reinvent)
- [`numpy`](https://numpy.org/) — field storage, obviously.
- [`scipy.spatial`](https://docs.scipy.org/doc/scipy/reference/spatial.html) — `Voronoi`, `cKDTree` for point queries.
- [`opensimplex`](https://github.com/lmas/opensimplex) or [`vnoise`](https://github.com/plottertools/vnoise) — noise generators. Avoid the GPL'd `noise` package if licensing matters.
- [`networkx`](https://networkx.org/) — for the Region adjacency graph. Overkill but the graph algorithms are free and battle-tested.
- [`watchfiles`](https://watchfiles.helpmanual.io/) — hot reload.

## v0 scope

Target: a single Python module, roughly 200–400 lines, plus a couple of demo scripts. Enough to demo both an open-world heightmap-with-biomes generator and a classic BSP dungeon using the same vocabulary.

**Required:**
- `World(width, height, seed)` with immutable copy-on-write semantics
- `world.fields: dict[str, ndarray]` and `world.regions: RegionTree`
- `.field(name, generator_or_array)` — assign or transform a named field
- `.fill(value)` — initialize a single-tile-type field (dungeon convenience)
- Noise generators: `noise.fbm`, `noise.worley`/`noise.voronoi`, `noise.const`
- `.where(predicate | region_name | callable)` returning a scoped `WorldView`
- `.dijkstra(name, goals, weights=None)` as the workhorse field op
- `.bsp(min_size)` — partition into Region tree
- `.voronoi(name, n_cells, relax=0)` — partition into Region tree via Lloyd-relaxed Voronoi
- `.scatter(layer_name, n, where=...)` for point placement
- `.render(backend="matplotlib")` for fast iteration (don't bikeshed the viewer in v0)

**Explicitly out of scope for v0:**
- Vector and tensor fields (architecture should accommodate; no API exposed)
- OSC / external sync
- Hot reload (next milestone, not v0 itself)
- WFC, constraint solvers, ML-based PCG
- Tile rendering with sprites — matplotlib is fine for v0
- 3D / hex grids (architecture should not preclude, but square 2D only for v0)
- Chunked / infinite worlds — v0 assumes finite, fully-materialized worlds. The internal field-access API should still go through `world.sample(x, y, "name")` rather than `world.fields["name"][x, y]` so that a chunked backend could be swapped in later, but v0 ships with the eager backend only.

## Stress-test target: three games, three constraint shapes

Not a v0 deliverable, but worth working toward early as a forcing function for the abstraction. The goal is that all three of the following can be expressed as chains in the same vocabulary, without one of them needing escape hatches the others don't:

1. **Realm of the Mad God-style realm.** Top-down 2D, fixed size, biome partition, enemy difficulty radiating outward from a central god-tier zone. This is the "easy" case and exercises the core API: Voronoi biome partition, a Dijkstra map with goals at the realm center for the difficulty gradient, `.scatter()` enemies weighted by that gradient and gated by biome. RotMG's resource-distribution constraints *are* field operations, so v0 should handle this directly.

2. **Age of Empires-style RTS map.** Multiple start positions with hard fairness constraints — each player needs roughly equal access to wood, food, gold, stone within some radius. This exercises the constraint layer (medium-term goal below). v0 can generate AoE-shaped maps that *look* right (Voronoi for forest/cliff regions, Poisson-disk scatter for resource piles, Dijkstra from start positions), but can't *guarantee* the fairness invariant without `.require(lambda w: balanced(w, "gold", around="starts", tolerance=0.1))` and backtracking. Reaching this case is the proof that the constraint layer is real.

3. **Minecraft-style 3D world (finite slice).** Volumetric terrain with ore veins, biomes that have vertical structure, cave systems. v0 is 2D-only, so this is gated on 3D field support — but the existing field abstraction should generalize cleanly: `(W, H, D)` ndarrays, 3D Perlin/Worley noise, 3D Dijkstra maps for cave connectivity. The forcing question is whether the operator implementations stay legible when generalized over dimension count.

If all three can be written as chains that share vocabulary — same `.field()`, same `.dijkstra()`, same `.where()`, just different generators and predicates — the abstraction is doing real work. If any of them requires bolting on a parallel API, something is wrong with the design.

## Future / stretch goals

**Near-term (v0.1–v0.3):**
- Hot reload via `watchfiles` + a small Tk or pygame window
- More dungeon primitives: `.cellular(birth, survive, iters)`, `.drunkard_walk(steps)`, `.connect_rooms(strategy)`
- More overworld primitives: `.rivers()`, `.erosion(iters)`, `.coastlines()`
- A `.every(n, fn)` operator: apply `fn` to every Nth Region in a partition
- Export to common formats: Tiled TMX, ASCII, PNG, JSON-with-entities

**Medium-term:**
- **Constraint satisfaction layer.** Mix imperative chained ops with declarative constraints — predicates on the `World` that get checked after generation, with backtrack/regenerate when violated. Examples of the *kinds* of invariants we'd want (not proposed syntax):
  - every room reachable from spawn (connectivity)
  - resource access balanced across all start positions within some tolerance (fairness)
  - at least one boss room per N normal rooms (compositional)
  - no two settlements within K tiles of each other (spacing)

  Concretely the API probably looks like `.require(lambda w: ...)` consistent with the rest of the chain, but the real design questions are open: what does the predicate return (bool? a violation report?), what's the retry strategy (full regen vs. local repair vs. parameter perturbation), and how does the chain know *which* prior step to back up to. Worth resolving these alongside the AoE stress test rather than in the abstract.
- **Vector fields.** Trailing-dim-2 arrays. Gradient/divergence/curl operators on scalar fields. This is where the "real physics sims" angle opens up — flow fields for rivers, wind, scent diffusion, faction influence.
- **Tensor fields.** Stress tensors for plate-tectonic-style elevation generation (à la [squeakyspacebar's writeup](https://squeakyspacebar.github.io/2017/07/12/Procedural-Map-Generation-With-Voronoi-Diagrams.html)). Strain fields for erosion. This is genuinely novel territory in PCG — most tools punt on it.
- **Diffusion and reaction-diffusion** as native ops. Gray-Scott patterns for organic-looking cave systems and biome boundaries. Connects directly to your stat-mech background — these are just discretized PDEs on the field.
- **3D fields** as the gateway to the Minecraft-style stress test. Generalize existing 2D operators to N-D where it's natural; accept a parallel 3D API for ops where it isn't.
- **A proper viewer.** Probably [`textual`](https://textual.textualize.io/) for terminal-native (matches your stated workflow), or a small pygame/moderngl window for image fields.

**Long-term / "what would make this a real research tool":**
- **Differentiable map gen.** Fields as torch/JAX tensors. Gradient-descent over map parameters to optimize for playability metrics. PCG-via-ML without the opacity of a black-box generator.
- **WFC integration.** [Wave Function Collapse](https://github.com/mxgmn/WaveFunctionCollapse) as a `.wfc(rules, tiles)` op that produces a categorical field. The library's job is to make WFC composable with other ops, not to reinvent it.
- **A genuinely live-codable mode.** Re-runnable scripts that can be hot-edited while a game is using the output. This is where the Strudel/Coldtype DNA really pays off, but it requires careful thinking about state and identity.
- **Game-system integration.** Spawn schedules, loot tables, faction territory simulation as additional layered fields. The map and the game it hosts become two views of the same field stack.
- **Vector/tensor visualization.** Streamline rendering for flow fields, ellipse fields for stress tensors. This is where the physics-sim aesthetic becomes genuinely useful — being able to *see* the underlying dynamics.

## Open questions to resolve during implementation

- **How do you express "this field is derived from these other fields"?** Pandas calls this `.assign(col=lambda df: ...)`. Should `.field("biome", lambda w: lookup(w["elevation"], w["moisture"]))` be the idiom, or should there be a more explicit `.derive(...)` for derived-vs-generated fields? Tentatively: one method, `.field()`, with the callable signature `(world) -> ndarray`.
- **How does the Region tree interact with `.where()`?** Specifically: if a user does `.where(region="forest").scatter("tree", n=100)`, where does that 100 apply — total, or per leaf-region under "forest"? Suggest: per-region by default with an `n_total=` override, since this is what gives you the Strudel-style "do the thing in each cell" semantics.
- **Mutability of `WorldView`.** A `WorldView` returned by `.where()` is a scoped proxy. When the chain leaves the scope (next method that doesn't make sense on a view, or explicit `.end_where()`), do we return a fresh `World` with the changes applied, or stay in view land? Suggest: every method on a view returns a new full `World` with the masked update applied. Views are ephemeral scoping devices, not first-class.

## Suggested first session in Claude Code

1. Set up the package structure: `pyproject.toml`, `src/ritornello/`, basic test scaffolding with pytest. Verify `ritornello` is available on PyPI before committing.
2. Implement `World` and `RegionTree` as bare dataclasses first — get the immutability and copy-on-write right before any actual generation.
3. Implement `.field()` and one noise generator (`fbm`). Render to matplotlib. Verify hot path works end-to-end on a trivial chain.
4. Implement `.dijkstra()`. This is the most important single operation; if its API doesn't feel right, the rest won't either.
5. Implement `.bsp()` returning a populated `RegionTree`. Implement `.rooms()` and `.connect()` on top.
6. Implement `.where()` and `WorldView`. Verify scoped ops work.
7. Two demo scripts: `demo_dungeon.py` and `demo_overworld.py`. If both work and both feel like they share a vocabulary, v0 is done.

## Post-v0 amendment: scope unification

**Status:** decided 2026-05-23, supersedes Core Design Decision #6 and resolves
Open Questions #2 and #3.

### What changed and why

v0 shipped `WorldView` as a separate proxy type returned by `.where(...)`. Two
problems surfaced once both demos were running:

1. **`WorldView` is half-built as a scope.** Its methods (`.field`, `.fill`,
   `.scatter`) all return a full `World`, so scope evaporates after one op. The
   design-doc framing of `.where()` as "scope for subsequent ops (plural)" is
   not what the implementation delivers — you get scope for *one* op, then
   you're back to an unscoped `World` and have to re-assert `.where(...)`.
2. **Per-leaf `.scatter(n=K)` inside `.where(region=R)` is a wart.** It treats
   the view as iteration, not scope, which is inconsistent with `.field`/`.fill`
   on the same view. The `n_total=` escape hatch exists because the default
   surprises people. The Strudel-style "do it per cell" idiom is real and worth
   keeping, but it belongs in its own named operation, not silently hiding
   inside `.scatter`.

The unifying observation: nearly every field-mutating operator on the v0.1+
roadmap (`.cellular`, `.drunkard_walk`, `.rivers`, `.erosion`, `.wfc`,
`.require`) wants both a scoped and an unscoped form. Carrying two parallel
implementations (`World.foo` and `WorldView.foo`) for each is the wrong
factoring. The right factoring is: **a `World` *is* a `WorldView` with
`mask = all-True`.** One operator vocabulary, parameterized by an implicit
mask context.

### The new model

`World` carries two new fields:

- `mask: ndarray | None` — `None` means "full domain"; otherwise a `(W, H)`
  boolean. Internal helper `_effective_mask(world)` short-circuits the
  masked-write path when `mask is None`.
- `scope_region: Region | None` — set when scope was established via
  `.where(region=R)`. Operations that need a rectangle (`.bsp`, `.voronoi`)
  consult this; mask-only scopes raise.

`WorldView` is deleted. `view.py` goes with it.

### Operator semantics in scope

| Op | Unscoped | Scoped |
|---|---|---|
| `.field`, `.fill` | as today | mask-blend into existing field |
| `.scatter(layer, n=)` | as today | candidate cells AND mask |
| `.dijkstra(name, goals=, weights=)` | as today | cells outside mask are impassable (bounded distance) |
| `.bsp(min_size=)` | partition root | partition `scope_region`; raise if scope is mask-only |
| `.voronoi(name, n_cells=)` | partition root | partition `scope_region` with sites inside mask; raise if mask-only |
| `.rooms`, `.connect` | walk all leaves | walk leaves under `scope_region` |
| `.render`, `.sample` | ignore scope (read-only) | ignore scope |

`.dijkstra` becoming naturally bounded is a sleeper win: "distance from spawn
within this floor" is a one-liner instead of a hand-built weights field with
infs.

### Scope navigation

- **`.where(mask | callable | region=R)`** narrows by AND-composition with the
  current mask. Nested `.where` keeps narrowing.
- **`.everywhere()`** clears scope (mask=None, scope_region=None). It's the
  inverse of `.where()` in plain English; the pairing reads.
- **`.foreach(region=R)`** is the home for the per-leaf iteration semantic
  extracted from v0's `.scatter`. Operationally a different mode of scope:
  "apply once per leaf under R with each leaf's mask" rather than "apply once
  with this mask." Implemented as a `scope_mode` flag consumed by the same
  operator implementations.

The pattern this enables:

```python
(world
   .<general world ops>
   .where(region="forest").field("moisture", *1.5).scatter("tree", n=400).everywhere()
   .where(region="mountain").bsp(min_size=12).rooms().connect().everywhere()
   .<more general ops>)
```

Each scoped chunk reads as territory carved out, worked, then released.

### Region naming

Sub-partitions created inside a scope are named under the parent:
`continent_A/voronoi/3`, not `voronoi/3`. This applies to both `.bsp`
(already does this via `{parent.name}/a{depth}`) and `.voronoi` (currently uses
a flat `voronoi/{k}` prefix — fix as part of the refactor).

### Resolution of open questions

- **Q2 (scatter scope):** `.scatter(n=K)` always means total. Per-leaf moves
  to `.foreach(region=R).scatter(n=K)`.
- **Q3 (WorldView mutability):** moot — `WorldView` is folded into `World`.
  The tentative answer in v0 ("views are ephemeral, methods return full
  Worlds") turned out to be insufficient; the real fix is to make scope a
  property of `World` itself.

### Migration

A `feature/scope-unification` branch lands the refactor as a small ordered
sequence of atomic commits:

1. Add `mask`, `scope_region` to `World`; helper for effective mask.
2. Move masked-write from `WorldView.field`/`.fill` into `World`.
3. `.scatter` becomes mask-aware; drop `n_total=` and per-leaf default.
4. `.dijkstra` becomes mask-aware (impassable outside).
5. `.bsp`/`.voronoi`/`.rooms`/`.connect` consult `scope_region`.
6. `.where()` returns a scoped `World` instead of a `WorldView`.
7. Add `.everywhere()`.
8. Add `.foreach(region=R)` and `scope_mode`.
9. Delete `WorldView` and `view.py`.
10. Fix `.voronoi` child naming to inherit parent prefix.
11. Update the architecture notes (the `WorldView` discussion, the
    region-scoped-scatter caveat, and the inventory of return types all
    change).
12. Update demos, tests, and downstream callers.

Steps 1–7 are the structural core; 8 is the iteration follow-up; 9–12 are
cleanup.

## Post-v0 amendment: scope composition and `.jux`

**Status:** decided 2026-05-23 alongside the `.jux(fn, axis=)` implementation
on `feature/jux`.

### What changed

`Scope` strategy objects now carry an optional `inner: Scope | None` field.
Successive scope-setting calls (`.foreach(R)`, `.jux(fn)`, future `.every(n, f)`)
push the new strategy at the inner-most slot of the existing chain via the
`_push_inner` helper. The earlier call becomes the outer wrapper; the later
call is the nested inner strategy. `Scope.apply()` does its own slice/iterate
work and, for each slice, either delegates to `inner.apply` or calls `op_fn`
directly.

This resolves the parking note in the v0 scope-unification amendment, which
left composition unsolved ("World.scope: Scope | None holds one strategy at a
time; chaining .jux(rev).every(3, fast(2)) overwrites"). The recursive-nest
option (vs. a flat scope stack) won because each subclass owns its slice
semantics and the composition reads as ordinary delegation — no central
dispatcher that has to understand every strategy.

### `.where(...)` now narrows

`.where(...)` AND-composes the new mask with any existing scope mask, instead
of overwriting. This matches the language used throughout the v0 amendment
("nested `.where` keeps narrowing") and was a latent bug only flagged by the
foreach-inside-jux test path, where the inner `.where(region=leaf.name)` would
otherwise drop the outer half-mask set by jux.

### `.jux(fn, axis="x")`

Strudel's `pat.jux(f) = stack(pan_left(pat), pan_right(f(pat)))` translated
to 2D: bisect the current effective mask along `axis`, run `op_fn` on the
first half, run `op_fn` followed by `fn` on the second half. `fn :: World ->
World` transforms the post-op world on the second half — identity reduces to
"run op on both halves independently." Empty halves (e.g. a foreach leaf
falling wholly on one side of the split) are skipped rather than raising.

### Composition reading order

`.foreach(R).jux(fn).scatter(...)` reads as: for each leaf of R, split into
halves, scatter on each side. The earlier scope is the outer loop; the later
scope is nested inside each outer iteration. This is the opposite of
Strudel's `pat.fast(2).rev() = rev(fast(2)(pat))` convention but matches how
chained methods normally read left-to-right in fluent APIs — each successive
call describes "what happens next, more deeply."
