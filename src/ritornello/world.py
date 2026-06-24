"""The World — immutable, copy-on-write container of fields and regions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .regions import Region, RegionTree
from .scope import Scope


@dataclass(frozen=True, slots=True)
class World:
    width: int
    height: int
    seed: int = 0
    spawn_counter: int = 0
    fields: Mapping[str, np.ndarray] = field(default_factory=dict)
    regions: RegionTree | None = None
    mask: np.ndarray | None = None
    scope_region: Region | None = None
    scope: Scope | None = None

    def __post_init__(self) -> None:
        if self.regions is None:
            object.__setattr__(self, "regions", RegionTree.empty(self.width, self.height))
        if not isinstance(self.fields, MappingProxyType):
            object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def is_scoped(self) -> bool:
        return self.mask is not None

    def effective_mask(self) -> np.ndarray:
        """Return the active scope mask, or an all-True mask if unscoped."""
        if self.mask is not None:
            return self.mask
        return np.ones(self.shape, dtype=bool)

    def _scope_target_region(self, op_name: str) -> Region:
        """Return the region that a partition-style op should operate within.

        Per the scope-unification "2b rule": partition/dungeon ops require a
        named region scope. A bare-mask scope (`.where(some_array)`) raises
        because there is no Region to graft children under.
        """
        if self.scope_region is not None:
            return self.scope_region
        if self.mask is not None:
            raise ValueError(
                f"{op_name}() requires a named region scope; "
                f"got a bare-mask scope with no Region. Use .where(region=...) instead."
            )
        return self.regions.root

    def _spawn(self) -> tuple[np.random.Generator, "World"]:
        """Derive a deterministic per-op RNG substream; return rng and a successor World.

        Each call yields a substream keyed by (seed, spawn_counter), and the successor
        bumps the counter so the next op gets an independent substream. Reordering
        chain operations shifts which substream each op receives, but for a fixed
        chain the result is fully deterministic.
        """
        seq = np.random.SeedSequence(self.seed, spawn_key=(self.spawn_counter,))
        rng = np.random.default_rng(seq)
        return rng, self._replace(spawn_counter=self.spawn_counter + 1)

    def _replace(self, **kwargs) -> "World":
        return replace(self, **kwargs)

    def _with_field(self, name: str, array: np.ndarray) -> "World":
        new_fields = dict(self.fields)
        new_fields[name] = array
        return self._replace(fields=new_fields)

    def sample(self, x: int, y: int, name: str):
        """Read a single field value at (x, y). Indirection point for a future
        chunked backend; do not bypass via `world.fields[name][x, y]` in library code."""
        return self.fields[name][x, y]

    def field(self, name: str, generator) -> "World":
        """Assign or compute a named field.

        `generator` may be a 2D ndarray of shape `(width, height)` or a callable
        `(world) -> ndarray`. Stochastic generators derive their RNG via
        `world._spawn()`. Each `.field()` call advances `spawn_counter` so a later
        op gets an independent RNG substream.

        If this world is scoped (via `.where(...)`), only cells inside the mask
        are written; values outside the mask are preserved.
        """
        new_arr = self._resolve_generator(generator)
        self._validate_shape(new_arr)
        if self.mask is None:
            result = new_arr
        elif name in self.fields:
            old = self.fields[name]
            if old.dtype == object or new_arr.dtype == object:
                result = np.array(old, copy=True, dtype=object)
                result[self.mask] = new_arr[self.mask]
            else:
                result = np.where(self.mask, new_arr, old)
        else:
            base = np.zeros(self.shape, dtype=new_arr.dtype)
            result = np.where(self.mask, new_arr, base)
        return self._with_field(name, result)._replace(spawn_counter=self.spawn_counter + 1)

    def fill(self, value, name: str = "terrain") -> "World":
        """Initialize a single-tile-type field with a constant value across the domain.

        Strings are stored in object-dtype arrays so later writes (e.g. carving 'floor'
        into a 'wall' field) don't get silently truncated by a fixed-width unicode dtype.

        If this world is scoped, only cells inside the mask are filled.
        """
        if self.mask is None:
            if isinstance(value, (str, bytes)):
                arr = np.empty(self.shape, dtype=object)
                arr[:] = value
            else:
                arr = np.full(self.shape, value)
            return self._with_field(name, arr)._replace(spawn_counter=self.spawn_counter + 1)

        if name in self.fields:
            old = self.fields[name]
            if isinstance(value, (str, bytes)) and old.dtype.kind in ("U", "S"):
                result = np.array(old, copy=True, dtype=object)
            else:
                result = np.array(old, copy=True)
            result[self.mask] = value
        else:
            if isinstance(value, (str, bytes)):
                result = np.empty(self.shape, dtype=object)
                result[:] = ""
            else:
                result = np.zeros(self.shape, dtype=type(value))
            result[self.mask] = value
        return self._with_field(name, result)._replace(spawn_counter=self.spawn_counter + 1)

    def _resolve_generator(self, generator) -> np.ndarray:
        if isinstance(generator, np.ndarray):
            return generator
        if callable(generator):
            return generator(self)
        raise TypeError(
            f"field generator must be an ndarray or callable(world)->ndarray; got {type(generator).__name__}"
        )

    def _validate_shape(self, arr: np.ndarray) -> None:
        if arr.shape[:2] != self.shape:
            raise ValueError(f"field shape {arr.shape} does not match world shape {self.shape}")

    def render(self, *, backend: str = "matplotlib", **kwargs):
        """Render this world. `backend='matplotlib'` is the only supported value in v0."""
        if backend == "matplotlib":
            from .render import render_matplotlib
            return render_matplotlib(self, **kwargs)
        raise ValueError(f"unknown render backend: {backend!r}")

    def where(self, mask_or_callable=None, *, region: str | None = None) -> "World":
        """Return a new World scoped to cells where the mask is true.

        Accepts either a positional boolean mask / callable `(world) -> bool mask`,
        or `region=NAME` to scope to a named region (rectangular or mask-shaped).
        If an outer scope is already active, the new mask **narrows** it by
        AND-composition — nested `.where(...)` keeps tightening. Scope is sticky:
        subsequent ops apply inside the mask until `.everywhere()` pops it.
        Partition/dungeon ops (`.bsp`, `.voronoi`, `.rooms`, `.connect`) require
        a named region scope and raise on a bare-mask scope.
        """
        mask, region_obj = _resolve_where_spec(self, mask_or_callable, region)
        if self.mask is not None:
            mask = mask & self.mask
        return self._replace(mask=mask, scope_region=region_obj)

    def everywhere(self) -> "World":
        """Pop scope: return a World with no mask, scope_region, or scope strategy.

        Use after a `.where(...)` or `.foreach(...)` block to resume operating
        on the full domain:
            world.where(R).field(...).fill(...).everywhere().scatter(...)
        """
        if self.mask is None and self.scope_region is None and self.scope is None:
            return self
        return self._replace(mask=None, scope_region=None, scope=None)

    def foreach(self, *, region: str) -> "World":
        """Return a World whose subsequent ops iterate per-leaf under `region`.

        The op runs once per leaf, with that leaf as the `.where(region=...)`
        scope. Currently honored only by `.scatter()`; other ops treat the
        foreach scope as an ordinary mask scope over the region. The foreach
        scope is sticky — call `.everywhere()` to pop it.

        When called on a world that already has a scope (e.g. inside `.jux(...)`),
        foreach pushes itself at the inner-most position of the existing chain
        rather than overwriting; the earlier scope wraps it.
        """
        from .scope import ForeachScope, _push_inner
        r = self.regions.find(region)
        if r is None:
            available = [x.name for x in self.regions.root.walk()]
            raise KeyError(f"region {region!r} not found; have {available!r}")
        new = ForeachScope(region=r)
        if self.scope is None:
            # Top-level foreach: also set mask so non-foreach-aware ops see scope.
            mask, region_obj = _resolve_where_spec(self, region=region)
            return self._replace(mask=mask, scope_region=region_obj, scope=new)
        return self._replace(scope=_push_inner(self.scope, new))

    def jux(self, fn, *, axis: str = "x") -> "World":
        """Strudel-style stereo split: apply the next op on one half of the
        scope, and apply the op followed by `fn` on the other half.

        `fn :: World -> World` is composed onto the second-half pipeline after
        the op runs. `axis` is `'x'` (default, left/right) or `'y'` (top/bottom).
        The split bisects the current effective mask geometrically — combine
        with `.where(...)` to constrain the split region.

        Sticky like other scope-setters: pop with `.everywhere()`. Composes
        with `.foreach(...)`; the earlier scope wraps the later one.
        """
        from .scope import JuxScope, _push_inner
        new = JuxScope(fn=fn, axis=axis)
        new_scope = new if self.scope is None else _push_inner(self.scope, new)
        return self._replace(scope=new_scope)

    def scatter(self, layer: str, n: int, *, where=None) -> "World":
        """Place `n` points uniformly into a boolean layer, optionally filtered by
        a `where=` mask or `(world) -> mask` callable. Existing layer points are
        preserved; scatter is additive.

        Behavior depends on the active scope:
        - No scope: `n` points across the whole domain.
        - `.where(mask_or_region)`: `n` points inside the mask.
        - `.foreach(region=R)`: `n` points **per leaf** under R.
        """
        if self.scope is not None:
            return self.scope.apply(self, lambda w: w.scatter(layer, n, where=where))
        from .scatter import get_or_init_layer, resolve_predicate, scatter_into
        rng, next_world = self._spawn()
        layer_arr = get_or_init_layer(self, layer)
        valid = resolve_predicate(self, where)
        if self.mask is not None:
            valid = valid & self.mask
        scatter_into(layer_arr, valid, n, rng)
        return next_world._replace(fields={**self.fields, layer: layer_arr})

    def voronoi(self, name: str, *, n_cells: int, relax: int = 0) -> "World":
        """Partition the domain into `n_cells` Lloyd-relaxed Voronoi cells.

        Writes a categorical field `name` of int cell-id labels and attaches one
        leaf Region per non-empty cell. Unscoped, children attach to the root;
        scoped via `.where(region=R)`, children attach under R and only cells
        inside R participate in the partition.
        """
        from .voronoi import partition
        rng, next_world = self._spawn()
        target = self._scope_target_region("voronoi")
        scope = self.scope_region  # None means "whole domain"
        labels, children = partition(self, n_cells=n_cells, relax=relax, rng=rng, scope=scope)

        if scope is not None:
            # Masked field write: preserve cells outside scope.
            mask = scope.mask if scope.mask is not None else None
            if mask is None:
                mask = np.zeros(self.shape, dtype=bool)
                x0, y0, x1, y1 = scope.bounds
                mask[x0:x1, y0:y1] = True
            if name in self.fields:
                existing = self.fields[name]
                labels_out = np.array(existing, copy=True)
                if labels_out.dtype != labels.dtype:
                    labels_out = labels_out.astype(labels.dtype)
            else:
                labels_out = np.full(self.shape, -1, dtype=labels.dtype)
            labels_out[mask] = labels[mask]
            new_target = target.with_children(tuple(children))
            new_regions = self.regions.replace_subtree(target.name, new_target)
            return next_world._replace(
                fields={**self.fields, name: labels_out},
                regions=new_regions,
                scope_region=new_target,
            )

        new_root = self.regions.root.with_children(tuple(children))
        return next_world._replace(
            fields={**self.fields, name: labels},
            regions=self.regions.with_root(new_root),
        )

    def bsp(self, min_size: int = 8) -> "World":
        """Partition the scope region into a BSP tree whose leaves are no smaller
        than `min_size` in either dimension. Unscoped, the root is partitioned;
        scoped via `.where(region=R)`, R is partitioned and its children replace
        the previous subtree. Mask-only scope raises (see `_scope_target_region`)."""
        from .bsp import bsp_partition
        rng, next_world = self._spawn()
        target = self._scope_target_region("bsp")
        new_target = bsp_partition(target, min_size, rng)
        if self.scope_region is not None:
            new_regions = self.regions.replace_subtree(target.name, new_target)
            return next_world._replace(regions=new_regions, scope_region=new_target)
        return next_world._replace(regions=self.regions.with_root(new_target))

    def rooms(
        self,
        *,
        field: str = "terrain",
        floor="floor",
        wall="wall",
        padding: int = 1,
    ) -> "World":
        """Carve a random room rectangle inside each leaf region, writing `floor`
        into the named field. If the field is absent it is initialized with `wall`.
        Scoped via `.where(region=R)`, only leaves under R are carved."""
        from .bsp import carve_rooms
        rng, next_world = self._spawn()
        target = self._scope_target_region("rooms")
        if field in self.fields:
            arr = np.array(self.fields[field], copy=True)
            if isinstance(floor, (str, bytes)) and arr.dtype.kind in ("U", "S"):
                arr = arr.astype(object)
        elif isinstance(wall, (str, bytes)) or isinstance(floor, (str, bytes)):
            arr = np.empty(self.shape, dtype=object)
            arr[:] = wall
        else:
            arr = np.full(self.shape, wall)
        new_target = carve_rooms(target, arr, padding=padding, floor=floor, rng=rng)
        if self.scope_region is not None:
            new_regions = self.regions.replace_subtree(target.name, new_target)
            return next_world._replace(
                fields={**self.fields, field: arr},
                regions=new_regions,
                scope_region=new_target,
            )
        return next_world._replace(
            fields={**self.fields, field: arr},
            regions=self.regions.with_root(new_target),
        )

    def connect(
        self,
        *,
        corridor: str = "dogleg",
        field: str = "terrain",
        floor="floor",
    ) -> "World":
        """Carve corridors so every leaf room is reachable from every other.
        Requires `.rooms()` (or equivalent room-metadata writes) to have run.
        Scoped via `.where(region=R)`, only leaves under R are connected."""
        from .bsp import connect_tree
        rng, next_world = self._spawn()
        target = self._scope_target_region("connect")
        if field not in self.fields:
            raise KeyError(f"connect() requires field {field!r}; run .rooms() first")
        arr = np.array(self.fields[field], copy=True)
        connect_tree(target, arr, floor=floor, strategy=corridor, rng=rng)
        return next_world._replace(fields={**self.fields, field: arr})

    def trace(self, name: str, *, source, field: str) -> "World":
        """Walk 4-connected gradient-descent on `field` from each `source`,
        painting visited cells into a boolean layer `name`.

        `source` is a single `(x, y)` point or an iterable of points. Each
        source descends independently, picking the strictly-lower neighbor at
        each step, and stops when it reaches a cell with value 0 or has no
        strictly-lower neighbor (local minimum / plateau).

        `field` names an existing numeric field, typically computed via
        `.dijkstra(...)`. Raises if a source lies on an `inf` (unreachable)
        cell. Additive: existing True cells in `name` are preserved.
        """
        from .trace import resolve_sources, trace_paths
        if field not in self.fields:
            raise KeyError(
                f"trace() field {field!r} not found; have {list(self.fields)}"
            )
        arr = self.fields[field]
        if arr.dtype == object or arr.dtype == bool:
            raise TypeError(
                f"trace() field {field!r} must be numeric; got dtype {arr.dtype}"
            )
        sources = resolve_sources(self, source)
        for x, y in sources:
            if not np.isfinite(arr[x, y]):
                raise ValueError(
                    f"trace() source ({x}, {y}) is unreachable: "
                    f"{field}[{x}, {y}] = {arr[x, y]}"
                )
        path = trace_paths(arr.astype(np.float64, copy=False), sources)
        if name in self.fields:
            existing = self.fields[name]
            if existing.dtype != bool:
                raise TypeError(
                    f"trace() target {name!r} exists with dtype {existing.dtype}; "
                    f"expected bool"
                )
            path = path | existing
        return self._with_field(name, path)._replace(
            spawn_counter=self.spawn_counter + 1
        )

    def erode(
        self,
        field: str = "elevation",
        *,
        n_droplets: int = 10_000,
        flow: str | None = "flow",
        sediment: str | None = "sediment",
        algorithm: str = "hydraulic",
    ) -> "World":
        """Hydraulic erosion: simulate `n_droplets` water particles descending
        `field` and write back the eroded heightmap, plus auxiliary `flow` and
        `sediment` fields.

        `field` is the source heightmap and the in-place write target
        (default `"elevation"`). `flow` accumulates droplet-cell visits; set
        to `None` to skip. `sediment` is the per-cell net `(deposit - erode)`
        for the run; set to `None` to skip. Auxiliary fields are additive
        across repeated calls.

        Inside a `.where(...)` scope, droplets only spawn in masked cells and
        die on stepping outside; out-of-scope elevation cells are preserved.
        """
        if self.scope is not None:
            return self.scope.apply(self, lambda w: w.erode(
                field, n_droplets=n_droplets, flow=flow,
                sediment=sediment, algorithm=algorithm,
            ))
        # TODO(jmm): add algorithm="thermal" for cheap slope-limited diffusion.
        if algorithm != "hydraulic":
            raise ValueError(
                f"erode() unknown algorithm {algorithm!r} (only 'hydraulic' in v0)"
            )
        if field not in self.fields:
            raise KeyError(
                f"erode() field {field!r} not found; have {list(self.fields)}"
            )
        src = self.fields[field]
        if src.dtype == object or src.dtype == bool:
            raise TypeError(
                f"erode() field {field!r} must be numeric; got dtype {src.dtype}"
            )

        from .erosion import hydraulic_erode
        rng, next_world = self._spawn()
        eroded, flow_acc, sed = hydraulic_erode(
            src.astype(np.float64, copy=True),
            n_droplets=n_droplets,
            rng=rng,
            mask=self.mask,
        )
        if self.mask is not None:
            eroded = np.where(self.mask, eroded, src.astype(np.float64, copy=False))

        new_fields = dict(self.fields)
        new_fields[field] = eroded
        if flow is not None:
            prior = self.fields.get(flow, 0.0)
            new_fields[flow] = flow_acc + prior
        if sediment is not None:
            prior = self.fields.get(sediment, 0.0)
            new_fields[sediment] = sed + prior
        return next_world._replace(fields=new_fields)

    def flood(
        self,
        field: str = "elevation",
        *,
        sea_level: float | None = 0.0,
        water: str | None = "water",
        water_depth: str | None = "water_depth",
    ) -> "World":
        """Priority-Flood basin filling — fills depressions to their spill
        levels and floods sub-`sea_level` cells as ocean.

        `field` is the heightmap to flood (default `"elevation"`). Writes two
        auxiliary fields by default: `water` (bool, True where wet) and
        `water_depth` (float ≥ 0). Pass `None` for either to skip it.

        `sea_level=None` runs pit-fill only (no ocean) — useful for closed
        geometries like dungeons. With a numeric `sea_level`, the boundary
        drains to a sea at that height: cells below it become ocean, and
        inland basins whose spill reaches the sea fill accordingly.

        Deterministic for a given input — repeated calls overwrite rather
        than accumulate (unlike `.erode()` and `.scatter()`).

        Inside a `.where(...)` scope, only in-mask cells are flooded; the
        mask edge acts as outflow boundary (same as the grid edge).
        """
        # TODO(jmm): teach .erode() to dump remaining sediment when a droplet
        # steps into a `water=True` cell, so deltas grow naturally over
        # repeated erode/flood cycles.
        if self.scope is not None:
            return self.scope.apply(self, lambda w: w.flood(
                field, sea_level=sea_level,
                water=water, water_depth=water_depth,
            ))
        if field not in self.fields:
            raise KeyError(
                f"flood() field {field!r} not found; have {list(self.fields)}"
            )
        src = self.fields[field]
        if src.dtype == object or src.dtype == bool:
            raise TypeError(
                f"flood() field {field!r} must be numeric; got dtype {src.dtype}"
            )

        from .flood import priority_flood
        _, next_world = self._spawn()  # bump counter even though flood is deterministic
        depth, wet = priority_flood(
            src.astype(np.float64, copy=False),
            sea_level=sea_level,
            mask=self.mask,
        )

        new_fields = dict(self.fields)
        if water_depth is not None:
            new_fields[water_depth] = depth
        if water is not None:
            new_fields[water] = wet
        return next_world._replace(fields=new_fields)

    def dijkstra(self, name: str, *, goals, weights: str | None = None) -> "World":
        """Compute a 4-connected multi-source Dijkstra distance field.

        Stored as a `(width, height)` float field. Unreachable cells are `np.inf`.

        `goals` may be: an iterable of `(x, y)` points, the name of an existing
        field (truthy cells are sources) or region (all cells in bounds are sources),
        or a callable `(world) -> bool mask`.

        `weights` is either `None` (uniform unit cost) or the name of a field
        whose values are per-cell traversal cost. Cells with `np.inf` cost are
        impassable. The goal cells themselves are seeded at distance 0 even if
        their own cost is infinite.
        """
        from .dijkstra import compute
        arr = compute(self, goals=goals, weights=weights)
        return self._with_field(name, arr)._replace(spawn_counter=self.spawn_counter + 1)


def _resolve_where_spec(world: "World", mask_or_callable=None, region: str | None = None):
    """Resolve a `where(...)` spec to `(mask, region_or_None)`."""
    if (mask_or_callable is None) == (region is None):
        raise TypeError("where() takes exactly one of: positional mask/callable, or region=")

    W, H = world.shape
    if region is not None:
        r = world.regions.find(region)
        if r is None:
            available = [x.name for x in world.regions.root.walk()]
            raise KeyError(f"region {region!r} not found; have {available!r}")
        if r.mask is not None:
            return r.mask, r
        mask = np.zeros((W, H), dtype=bool)
        x0, y0, x1, y1 = r.bounds
        mask[x0:x1, y0:y1] = True
        return mask, r

    if isinstance(mask_or_callable, np.ndarray):
        arr = mask_or_callable
    elif callable(mask_or_callable):
        arr = mask_or_callable(world)
    else:
        raise TypeError(
            f"where() expected mask ndarray, callable, or region=; got {type(mask_or_callable).__name__}"
        )

    arr = np.asarray(arr)
    if arr.shape != (W, H):
        raise ValueError(f"where() mask has shape {arr.shape}; expected {(W, H)}")
    return arr.astype(bool, copy=False), None
