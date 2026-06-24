"""Binary space partition, room carving, and corridor connection.

Together these are enough to generate a classic Brogue-style room-and-corridor
dungeon as a chain: `World.fill('wall').bsp(8).rooms().connect()`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .regions import Region

if TYPE_CHECKING:
    from .world import World


def bsp_partition(region: Region, min_size: int, rng: np.random.Generator) -> Region:
    """Recursively split `region` into a binary tree whose leaves are no smaller
    than `min_size` in either dimension. Returns a new Region; the input is unchanged."""
    return _split(region, min_size, rng, depth=0)


def _split(region: Region, min_size: int, rng: np.random.Generator, depth: int) -> Region:
    w, h = region.width, region.height
    can_split_v = w >= 2 * min_size  # vertical cut, splits x-axis
    can_split_h = h >= 2 * min_size  # horizontal cut, splits y-axis

    if not can_split_v and not can_split_h:
        return region

    if can_split_v and can_split_h:
        if w > h:
            axis = "v"
        elif h > w:
            axis = "h"
        else:
            axis = "v" if rng.random() < 0.5 else "h"
    else:
        axis = "v" if can_split_v else "h"

    x0, y0, x1, y1 = region.bounds
    if axis == "v":
        cut = int(rng.integers(x0 + min_size, x1 - min_size + 1))
        a_bounds = (x0, y0, cut, y1)
        b_bounds = (cut, y0, x1, y1)
    else:
        cut = int(rng.integers(y0 + min_size, y1 - min_size + 1))
        a_bounds = (x0, y0, x1, cut)
        b_bounds = (x0, cut, x1, y1)

    a = _split(Region(name=f"{region.name}/a{depth}", bounds=a_bounds), min_size, rng, depth + 1)
    b = _split(Region(name=f"{region.name}/b{depth}", bounds=b_bounds), min_size, rng, depth + 1)
    return region.with_children((a, b))


def carve_rooms(
    region: Region,
    arr: np.ndarray,
    *,
    padding: int,
    floor,
    rng: np.random.Generator,
) -> Region:
    """Walk the region tree, choosing a random room rectangle inside each leaf and
    writing `floor` into those cells of `arr`. Returns a new region tree whose
    leaves carry their room bounds in `metadata['room']`."""
    if region.is_leaf:
        x0, y0, x1, y1 = region.bounds
        inner_w = x1 - x0 - 2 * padding
        inner_h = y1 - y0 - 2 * padding
        if inner_w < 1 or inner_h < 1:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            arr[cx, cy] = floor
            new_meta = {**region.metadata, "room": (cx, cy, cx + 1, cy + 1)}
            return replace(region, metadata=new_meta)

        room_w = int(rng.integers(max(1, inner_w // 2), inner_w + 1))
        room_h = int(rng.integers(max(1, inner_h // 2), inner_h + 1))
        rx0 = x0 + padding + int(rng.integers(0, inner_w - room_w + 1))
        ry0 = y0 + padding + int(rng.integers(0, inner_h - room_h + 1))
        rx1 = rx0 + room_w
        ry1 = ry0 + room_h
        arr[rx0:rx1, ry0:ry1] = floor
        new_meta = {**region.metadata, "room": (rx0, ry0, rx1, ry1)}
        return replace(region, metadata=new_meta)

    new_children = tuple(
        carve_rooms(c, arr, padding=padding, floor=floor, rng=rng)
        for c in region.children
    )
    return region.with_children(new_children)


def connect_tree(
    region: Region,
    arr: np.ndarray,
    *,
    floor,
    strategy: str,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Carve corridors so that every room under `region` is reachable from every other.
    Returns the (x, y) center of one representative room in this subtree, for use by
    the parent recursion."""
    if region.is_leaf:
        return _room_center(region)
    centers = [
        connect_tree(c, arr, floor=floor, strategy=strategy, rng=rng)
        for c in region.children
    ]
    for a, b in zip(centers[:-1], centers[1:]):
        _carve_corridor(arr, a, b, floor=floor, strategy=strategy, rng=rng)
    return centers[0]


def _room_center(region: Region) -> tuple[int, int]:
    room = region.metadata.get("room")
    if room is None:
        x0, y0, x1, y1 = region.bounds
        return ((x0 + x1) // 2, (y0 + y1) // 2)
    rx0, ry0, rx1, ry1 = room
    return ((rx0 + rx1) // 2, (ry0 + ry1) // 2)


def _carve_corridor(
    arr: np.ndarray,
    src: tuple[int, int],
    dst: tuple[int, int],
    *,
    floor,
    strategy: str,
    rng: np.random.Generator,
) -> None:
    x0, y0 = src
    x1, y1 = dst
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)

    if strategy == "straight":
        arr[xmin : xmax + 1, y0] = floor
        arr[x1, ymin : ymax + 1] = floor
        return

    if strategy == "dogleg":
        if rng.random() < 0.5:
            arr[xmin : xmax + 1, y0] = floor
            arr[x1, ymin : ymax + 1] = floor
        else:
            arr[x0, ymin : ymax + 1] = floor
            arr[xmin : xmax + 1, y1] = floor
        return

    raise ValueError(f"unknown corridor strategy: {strategy!r}")
