"""Classic Brogue-style BSP dungeon, exercised end to end.

Generates a dungeon with `fill / bsp / rooms / connect`, computes a Dijkstra
distance field from the spawn, places the exit at the farthest reachable cell,
and scatters monsters into rooms far enough from spawn. Renders the result as PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ritornello import World


def main() -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "demo_output"
    out_dir.mkdir(exist_ok=True)

    w = (
        World(80, 50, seed=7)
        .fill("wall")
        .bsp(min_size=8)
        .rooms()
        .connect(corridor="dogleg")
    )

    spawn_room = w.regions.leaves()[0].metadata["room"]
    sx = (spawn_room[0] + spawn_room[2]) // 2
    sy = (spawn_room[1] + spawn_room[3]) // 2

    w = (
        w.field(
            "walkable",
            lambda world: np.where(world.fields["terrain"] == "floor", 1.0, np.inf),
        )
        .dijkstra("dist_from_spawn", goals=[(sx, sy)], weights="walkable")
    )

    dist = w.fields["dist_from_spawn"]
    finite = np.where(np.isfinite(dist), dist, -1)
    ex, ey = np.unravel_index(np.argmax(finite), finite.shape)
    exit_mask = np.zeros(w.shape, dtype=bool)
    exit_mask[ex, ey] = True
    w = w.field("exit", exit_mask)

    w = w.scatter(
        "monster",
        n=15,
        where=lambda world: (
            (world.fields["terrain"] == "floor")
            & np.isfinite(world.fields["dist_from_spawn"])
            & (world.fields["dist_from_spawn"] > 10)
        ),
    )

    # Render: terrain coded as int, with overlays for spawn, exit, and monsters.
    terrain_code = np.where(w.fields["terrain"] == "floor", 1, 0).astype(np.int8)
    w = w.field("terrain_code", terrain_code)

    fig = w.render(field="terrain_code", cmap="bone", show=False)
    ax = fig.axes[0]
    ax.scatter([sx], [sy], c="lime", s=80, marker="*", label="spawn")
    ax.scatter([ex], [ey], c="red", s=80, marker="X", label="exit")
    mx, my = np.nonzero(w.fields["monster"])
    ax.scatter(mx, my, c="orange", s=20, marker="o", label="monster")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("ritornello: BSP dungeon")

    output = out_dir / "demo_dungeon.png"
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {output}")
    print(f"  rooms: {len(w.regions.leaves())}")
    print(f"  spawn: {(sx, sy)}  exit: {(ex, ey)}  monsters: {int(w.fields['monster'].sum())}")
    return output


if __name__ == "__main__":
    main()
