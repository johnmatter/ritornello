"""Region tree: hierarchical partition of the World's spatial domain."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterator

import numpy as np


Bounds = tuple[int, int, int, int]  # (x0, y0, x1, y1), half-open


@dataclass(frozen=True, slots=True)
class Region:
    name: str
    bounds: Bounds
    children: tuple["Region", ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    mask: np.ndarray | None = None  # if set, the region is mask-shaped, not rectangular

    @property
    def width(self) -> int:
        return self.bounds[2] - self.bounds[0]

    @property
    def height(self) -> int:
        return self.bounds[3] - self.bounds[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def leaves(self) -> Iterator["Region"]:
        if self.is_leaf:
            yield self
            return
        for c in self.children:
            yield from c.leaves()

    def walk(self) -> Iterator["Region"]:
        yield self
        for c in self.children:
            yield from c.walk()

    def with_children(self, children: tuple["Region", ...]) -> "Region":
        return replace(self, children=children)


@dataclass(frozen=True, slots=True)
class RegionTree:
    root: Region

    @classmethod
    def empty(cls, width: int, height: int, name: str = "world") -> "RegionTree":
        return cls(root=Region(name=name, bounds=(0, 0, width, height)))

    def leaves(self) -> list[Region]:
        return list(self.root.leaves())

    def find(self, name: str) -> Region | None:
        for r in self.root.walk():
            if r.name == name:
                return r
        return None

    def with_root(self, root: Region) -> "RegionTree":
        return replace(self, root=root)

    def replace_subtree(self, name: str, new_region: Region) -> "RegionTree":
        """Return a new tree with the subtree named `name` swapped for `new_region`."""
        replaced = _replace_in(self.root, name, new_region)
        if replaced is None:
            raise KeyError(f"region {name!r} not found in tree")
        return self.with_root(replaced)


def _replace_in(region: Region, name: str, new_region: Region) -> Region | None:
    if region.name == name:
        return new_region
    found = False
    new_children = []
    for c in region.children:
        replaced = _replace_in(c, name, new_region)
        if replaced is not None:
            new_children.append(replaced)
            found = True
        else:
            new_children.append(c)
    if not found:
        return None
    return region.with_children(tuple(new_children))
