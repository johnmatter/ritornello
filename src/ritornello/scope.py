"""Scope strategies: how an operator is applied across a World.

A `Scope` is a small strategy object held on `World.scope`. When set, operators
that opt into scope-dispatch (currently just `.scatter`) hand themselves to
`Scope.apply()`, which decides how to run the op — once, per-leaf, split-and-
combined, etc. Default (no scope set) means "apply the op once to the World."

Scopes **compose** via the optional `inner` field on each subclass: chaining
`.foreach(R).jux(fn)` makes foreach the outer wrapper (one iteration per leaf
of R) and jux the inner strategy (within each leaf, split into halves). Each
subsequent scope-setting call pushes itself at the inner-most position of the
existing chain via `_push_inner`. When a Scope's `apply` runs, it does its own
slice/iterate work and, for each slice, either delegates to `inner.apply` or
calls `op_fn` directly.

Subclasses currently in v0:
- `ForeachScope`: iterate over leaves of a region.
- `JuxScope`: Strudel-style stereo split — op on one half, op-then-fn on the other.

Future combinators like `.every(n, f)` drop in as new subclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from .regions import Region
    from .world import World


class Scope:
    """Base class. Subclasses override `apply()` and carry an optional `inner`."""

    inner: "Scope | None"

    def apply(self, world: "World", op_fn: Callable[["World"], "World"]) -> "World":
        raise NotImplementedError

    def with_inner(self, new_inner: "Scope | None") -> "Scope":
        return replace(self, inner=new_inner)


@dataclass(frozen=True)
class ForeachScope(Scope):
    """Apply the operator once per leaf under `region`, with the leaf as the
    `.where(region=...)` scope. Sticky: the foreach scope is restored on the
    returned World so subsequent ops also iterate, until `.everywhere()`.

    If `inner` is set, each per-leaf step delegates to `inner.apply` rather
    than running `op_fn` directly — this is how `.foreach(R).jux(fn)` composes.
    """

    region: "Region"
    inner: "Scope | None" = None

    def apply(self, world: "World", op_fn: Callable[["World"], "World"]) -> "World":
        # Strip my own scope so per-leaf runs don't re-dispatch through me.
        result = world._replace(scope=None)
        for leaf in self.region.leaves():
            scoped = result.where(region=leaf.name)
            if self.inner is not None:
                scoped = scoped._replace(scope=self.inner)
                step = scoped.scope.apply(scoped, op_fn)
            else:
                step = op_fn(scoped)
            # Between iterations, reset to the OUTER mask (not None), so the
            # next leaf's .where(...) AND-composes against the outer scope —
            # e.g. preserving a jux half-mask when foreach is the inner scope.
            result = step._replace(
                mask=world.mask, scope_region=world.scope_region, scope=None
            )
        # Restore the world's outer scope state, keeping myself as the strategy.
        return result._replace(
            mask=world.mask,
            scope_region=world.scope_region,
            scope=self,
        )


@dataclass(frozen=True)
class JuxScope(Scope):
    """Strudel-style stereo split. Bisect the current effective mask along
    `axis` ('x' or 'y'); apply `op_fn` on the first half, then apply `op_fn`
    followed by `fn` on the second half.

    `fn :: World -> World` transforms the post-op world on the second half.
    Identity `fn` reduces to "run the op on both halves independently."
    """

    fn: Callable[["World"], "World"]
    axis: str = "x"
    inner: "Scope | None" = None

    def apply(self, world: "World", op_fn: Callable[["World"], "World"]) -> "World":
        if self.axis not in ("x", "y"):
            raise ValueError(f"jux axis must be 'x' or 'y'; got {self.axis!r}")
        W, H = world.shape
        full = world.effective_mask()
        geom = np.zeros((W, H), dtype=bool)
        if self.axis == "x":
            geom[: W // 2, :] = True
        else:
            geom[:, : H // 2] = True
        first_mask = full & geom
        second_mask = full & ~geom

        base = world._replace(scope=None)

        # First half: run the op (skip if this half is empty under the
        # current scope — e.g. a foreach leaf that falls wholly on one side).
        if first_mask.any():
            first_w = base._replace(mask=first_mask, scope_region=None)
            if self.inner is not None:
                first_w = first_w._replace(scope=self.inner)
                after_first = first_w.scope.apply(first_w, op_fn)
            else:
                after_first = op_fn(first_w)
            after_first = after_first._replace(mask=None, scope_region=None, scope=None)
        else:
            after_first = base

        # Second half: run the op, then apply fn (both scoped to second_mask).
        if second_mask.any():
            second_w = after_first._replace(mask=second_mask, scope_region=None)
            if self.inner is not None:
                second_w = second_w._replace(scope=self.inner)
                after_op = second_w.scope.apply(second_w, op_fn)
            else:
                after_op = op_fn(second_w)
            after_op = after_op._replace(mask=second_mask, scope_region=None, scope=None)
            after_fn = self.fn(after_op)
            after_fn = after_fn._replace(mask=None, scope_region=None, scope=None)
        else:
            after_fn = after_first

        return after_fn._replace(
            mask=world.mask,
            scope_region=world.scope_region,
            scope=self,
        )


def _push_inner(outer: "Scope | None", new: "Scope") -> "Scope":
    """Attach `new` at the inner-most position of the chain rooted at `outer`.

    `_push_inner(None, X) == X`. When `outer` already has children, recurse
    until an empty `inner` slot is found. This is how successive scope-setting
    methods (`.foreach`, `.jux`, future `.every`) compose without overwriting.
    """
    if outer is None:
        return new
    if outer.inner is None:
        return outer.with_inner(new)
    return outer.with_inner(_push_inner(outer.inner, new))
