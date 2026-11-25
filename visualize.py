"""Draw a 2D or 3D maze before and after refinement to an image file."""

from collections import deque
from itertools import combinations

import matplotlib.pyplot as plt

NODE, WALL = "#2563eb", "#1a1a1a"
ORIGINAL, KEPT, REMOVED = "#94a3b8", "#10b981", "#ef4444"
VALID = "#047857"


def visualize(filename, resolution, kind, G, G_refined):
    """
    Top row: G. Bottom row: G_refined, with removed edges in dashed red.
    The result of check_correctness is printed above the plots.

    filename:   image file to write
    resolution: dots per inch
    kind:       "2D" (maze walls + graph) or "3D" (3D view + one panel per layer)
    G:          original maze, adjacency list {vertex: [neighbours]}; vertices
                are 1-indexed, (row, col) in 2D and (x, y, z) in 3D
    G_refined:  refined maze G', a subgraph of G on the same vertices
    """
    if kind not in ("2D", "3D"):
        raise ValueError(f"kind must be '2D' or '3D', got {kind!r}")
    before, after = _edges(G), _edges(G_refined)
    if set(G) != set(G_refined) or not after <= before:
        raise ValueError("G_refined must be a subgraph of G on the same vertices")
    removed = before - after

    rows = [
        (before, set(), ORIGINAL, f"Original ({len(before)} edges)"),
        (after, removed, KEPT, f"Refined ({len(after)} edges, {len(removed)} removed)"),
    ]
    fig = (_figure_2d if kind == "2D" else _figure_3d)(G, rows)
    fig.patch.set_facecolor("white")
    valid, summary = check_correctness(G, G_refined)
    fig.tight_layout()
    fig.text(0.5, 1.01, summary, ha="center", va="bottom", fontsize=13,
             fontweight="bold", color=VALID if valid else REMOVED)
    fig.savefig(filename, dpi=resolution, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def check_correctness(G, G_refined):
    """
    Check d_G'(u, v) <= d_G(u, v) + 2 for the endpoints of every edge of G and
    of G', and for every vertex pair. The edges alone are not sufficient:
    detours can add up along a path even when each edge passes.

    Returns (valid, summary text).
    """
    pairs = {(min(u, v), max(u, v)) for u, v in combinations(G, 2)}
    dist = {s: _distances(G, s) for s in G}
    dist_refined = {s: _distances(G_refined, s) for s in G}
    inf = float("inf")

    def stretch(u, v):
        before, after = dist[u].get(v, inf), dist_refined[u].get(v, inf)
        return 0 if before == inf else after - before

    stretches = {(u, v): stretch(u, v) for u, v in pairs}

    def passed(group):
        return f"{sum(stretches[p] <= 2 for p in group)}/{len(group)}"

    worst = max(stretches.values(), default=0)
    valid = worst <= 2
    summary = (
        f"{'VALID' if valid else 'INVALID'}: d_G'(u,v) \u2264 d_G(u,v) + 2\n"
        f"edges of G: {passed(_edges(G))} pass  |  "
        f"edges of G': {passed(_edges(G_refined))} pass  |  "
        f"all pairs: {passed(pairs)} pass\n"
        f"largest increase: "
        + ("disconnected" if worst == inf else f"+{worst}")
    )
    return valid, summary


def _distances(G, s):
    """BFS distances from s."""
    dist = {s: 0}
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in G[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def _edges(G):
    """Set of edges, each as a sorted vertex pair."""
    return {(min(u, v), max(u, v)) for u in G for v in G[u]}


def _scale(G):
    """Shrinks 2D marks on large grids so that nodes do not hide edges."""
    return min(1, 10 / max(max(v) for v in G))


def _styled(kept, removed, color):
    """Every edge with its line style."""
    return ([(e, dict(color=color, lw=2.5)) for e in kept]
            + [(e, dict(color=REMOVED, lw=2, ls="--")) for e in removed])


def _setup(ax, title):
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.axis("off")


def _figure_2d(G, rows):
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for (walls, graph), (kept, removed, color, title) in zip(axes, rows):
        _draw_walls(walls, G, kept, removed, title)
        _draw_graph(graph, G, kept, removed, color, title)
    return fig


def _draw_walls(ax, G, kept, removed, title):
    """Maze cells; a removed edge is a new wall, drawn in dashed red."""
    n = max(r for r, _ in G)
    m = max(c for _, c in G)
    k = _scale(G)

    def wall(xs, ys, edge=None):
        if edge in removed:
            ax.plot(xs, ys, color=REMOVED, lw=4 * k, ls="--", zorder=2.5)
        elif edge not in kept:
            ax.plot(xs, ys, color=WALL, lw=4 * k, solid_capstyle="round")

    wall([.5, m + .5], [-.5, -.5])
    wall([.5, .5], [-n - .5, -.5])
    for r in range(1, n + 1):
        for c in range(1, m + 1):
            wall([c + .5, c + .5], [-r - .5, -r + .5], ((r, c), (r, c + 1)))
            wall([c - .5, c + .5], [-r - .5, -r - .5], ((r, c), (r + 1, c)))
    ax.scatter([c for _, c in G], [-r for r, _ in G], s=60 * k**2, c=NODE,
               edgecolors="white", linewidths=2 * k, zorder=3)
    _setup(ax, title)


def _draw_graph(ax, G, kept, removed, color, title):
    """Vertices at grid positions, edges as line segments."""
    k = _scale(G)
    for ((r1, c1), (r2, c2)), style in _styled(kept, removed, color):
        ax.plot([c1, c2], [-r1, -r2], **{**style, "lw": style["lw"] * k})
    ax.scatter([c for _, c in G], [-r for r, _ in G], s=120 * k**2, c=NODE,
               edgecolors="white", linewidths=2 * k, zorder=3, clip_on=False)
    _setup(ax, title)


def _figure_3d(G, rows):
    layers = sorted({z for _, _, z in G})
    fig = plt.figure(figsize=(8 + 4 * len(layers), 14))
    grid = fig.add_gridspec(2, 1 + len(layers), width_ratios=[2] + [1] * len(layers))
    for i, (kept, removed, color, title) in enumerate(rows):
        edges = _styled(kept, removed, color)
        _draw_3d(fig.add_subplot(grid[i, 0], projection="3d"), G, edges, title)
        for j, z in enumerate(layers, start=1):
            _draw_layer(fig.add_subplot(grid[i, j]), G, edges, z)
    fig.text(0.5, -0.01, "Layer panels: lines are edges within the layer; a ring is an "
             "edge to the layer above (small) or below (large). Dashed red: removed.",
             ha="center", fontsize=10, color="#475569")
    return fig


def _draw_3d(ax, G, edges, title):
    for (u, v), style in edges:
        ax.plot(*zip(u, v), **style)
    ax.scatter(*zip(*G), s=60, c=NODE, edgecolors="white", linewidths=1.5,
               depthshade=False)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z (layer)")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.view_init(elev=22, azim=-58)


def _draw_layer(ax, G, edges, z):
    for (u, v), style in edges:
        if u[2] == z == v[2]:
            ax.plot([u[1], v[1]], [-u[0], -v[0]], **style)
        elif z in (u[2], v[2]):                        # edge between layers
            x, y = u[:2]                               # same (x, y) at both ends
            above = max(u[2], v[2]) > z
            ax.add_patch(plt.Circle((y, -x), 0.17 if above else 0.25, fill=False,
                                    zorder=2, **style))
    layer = [v for v in G if v[2] == z]
    ax.scatter([y for _, y, _ in layer], [-x for x, _, _ in layer], s=70, c=NODE,
               edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_xlim(0.5, max(y for _, y, _ in G) + 0.5)
    ax.set_ylim(-max(x for x, _, _ in G) - 0.5, -0.5)
    _setup(ax, f"Layer z={z}")
