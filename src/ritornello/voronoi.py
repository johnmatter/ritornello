"""Lloyd-relaxed Voronoi partition.

Produces a categorical `(W, H)` field of cell indices and a flat list of Region
children (one per cell, name-prefixed) under the existing root region.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from .regions import Region

if TYPE_CHECKING:
    from .world import World


def partition(
    world: "World",
    *,
    n_cells: int,
    relax: int,
    rng: np.random.Generator,
    scope: Region | None = None,
) -> tuple[np.ndarray, list[Region]]:
    """Return `(label_field, region_children)` for an n-cell Voronoi partition
    with `relax` Lloyd iterations. `label_field` is shape `(W, H)` of int cell ids.

    If `scope` is provided, sites are placed within its bounds, labels are only
    computed for cells inside its mask, and children are name-prefixed under it.
    """
    W, H = world.shape

    if scope is None:
        scope_mask = np.ones((W, H), dtype=bool)
        x0, y0, x1, y1 = 0, 0, W, H
        parent_name = world.regions.root.name
    else:
        x0, y0, x1, y1 = scope.bounds
        if scope.mask is not None:
            scope_mask = scope.mask
        else:
            scope_mask = np.zeros((W, H), dtype=bool)
            scope_mask[x0:x1, y0:y1] = True
        parent_name = scope.name
    prefix = f"{parent_name}/voronoi"

    sites = rng.uniform(low=[x0, y0], high=[x1, y1], size=(n_cells, 2))

    # Only cells inside the scope mask participate in label assignment / centroid.
    ix_all, iy_all = np.nonzero(scope_mask)
    grid_pts = np.column_stack([ix_all, iy_all])  # (M, 2)

    for _ in range(relax):
        tree = cKDTree(sites)
        _, idx = tree.query(grid_pts)
        new_sites = np.empty_like(sites)
        for k in range(n_cells):
            cell = idx == k
            if cell.any():
                new_sites[k] = (ix_all[cell].mean(), iy_all[cell].mean())
            else:
                new_sites[k] = sites[k]
        sites = new_sites

    tree = cKDTree(sites)
    _, idx = tree.query(grid_pts)
    labels = np.full((W, H), -1, dtype=np.int32)
    labels[ix_all, iy_all] = idx.astype(np.int32)

    children = []
    for k in range(n_cells):
        mask = labels == k
        if not mask.any():
            continue
        ix, iy = np.nonzero(mask)
        bounds = (int(ix.min()), int(iy.min()), int(ix.max()) + 1, int(iy.max()) + 1)
        children.append(
            Region(name=f"{prefix}/{k}", bounds=bounds, mask=mask)
        )
    return labels, children
