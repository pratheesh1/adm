"""
Plot each test case before and after refinement, side by side.

Takes an input file and an output file in the same format (one graph per line,
'#' lines naming the cases), with the same number of cases in the same order:
the output file is one written by baseline.py or fasterAlgo.py. Writes one
image per case to plots/<output>_<NN>.png. 2D and 3D cases are drawn; skipped
cases and cases in more than 3 dimensions are listed and not drawn.

2D cases: left the maze, right the refinement; the top row shows the maze as
walls and cells, the bottom row as a graph. Removed edges are dashed red.
3D cases: the first coordinate is the layer (the elevator axis of the highway
construction). The top row is a 3D view; below it, one panel per layer.

Usage (needs matplotlib):
    python3 plot_tests.py test-input/plot_test.txt test-output/plot_test_exact_output.txt
"""

import ast
import os
import sys
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NODE, WALL = "#2563eb", "#1a1a1a"
ORIGINAL, KEPT, REMOVED = "#94a3b8", "#10b981", "#ef4444"
VALID = "#047857"
OUT_DIR = "plots"


def read_cases(path):
    """(name, graph) pairs; a graph is None for a skipped case."""
    cases, name = [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                name = line[1:].strip()
                continue
            cases.append((name or f"case {len(cases) + 1}", ast.literal_eval(line)))
            name = None
    return cases


def edges(G):
    return {(min(u, v), max(u, v)) for u in G for v in G[u]}


def distances(G, s):
    dist = {s: 0}
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for w in G[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                queue.append(w)
    return dist


def check(G, R):
    """(valid, text): the largest increase d_R - d_G over all pairs."""
    worst = 0
    for s in G:
        dg, dr = distances(G, s), distances(R, s)
        if len(dr) < len(dg):
            return False, "INVALID: the refinement is disconnected"
        worst = max(worst, max(dr[v] - dg[v] for v in dg))
    valid = worst <= 2
    return valid, (f"{'VALID' if valid else 'INVALID'}: largest increase over "
                   f"all pairs is +{worst} (allowed: +2)")


# ---------------------------------------------------------------------------
# 2D
# ---------------------------------------------------------------------------

def scale(G):
    """Shrink marks on large grids so that nodes do not hide edges."""
    return min(1, 8 / max(max(v) for v in G))


def styled(kept, removed, color, k):
    return ([(e, dict(color=color, lw=2.5 * k)) for e in kept]
            + [(e, dict(color=REMOVED, lw=2 * k, ls="--")) for e in removed])


def setup(ax, title):
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.axis("off")


def draw_walls(ax, G, kept, removed, title):
    """Maze cells; a missing edge is a wall, a removed edge a dashed red wall."""
    n, m = max(r for r, _ in G), max(c for _, c in G)
    k = scale(G)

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
    ax.scatter([c for _, c in G], [-r for r, _ in G], s=60 * k ** 2, c=NODE,
               edgecolors="white", linewidths=2 * k, zorder=3)
    setup(ax, title)


def draw_graph(ax, G, kept, removed, color, title):
    k = scale(G)
    for ((r1, c1), (r2, c2)), style in styled(kept, removed, color, k):
        ax.plot([c1, c2], [-r1, -r2], **style)
    ax.scatter([c for _, c in G], [-r for r, _ in G], s=120 * k ** 2, c=NODE,
               edgecolors="white", linewidths=2 * k, zorder=3, clip_on=False)
    setup(ax, title)


def figure_2d(G, panels):
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for col, (kept, removed, color, title) in enumerate(panels):
        draw_walls(axes[0, col], G, kept, removed, title)
        draw_graph(axes[1, col], G, kept, removed, color, "")
    return fig


# ---------------------------------------------------------------------------
# 3D: layer = first coordinate, drawn vertically
# ---------------------------------------------------------------------------

def figure_3d(G, panels):
    layers = sorted({v[0] for v in G})
    L = len(layers)
    fig = plt.figure(figsize=(6 * 2, 6 + 3.2))
    grid = fig.add_gridspec(2, 2 * L, height_ratios=[2, 1])
    for col, (kept, removed, color, title) in enumerate(panels):
        lines = styled(kept, removed, color, 1)
        ax = fig.add_subplot(grid[0, col * L:(col + 1) * L], projection="3d")
        for (u, v), style in lines:
            ax.plot([u[2], v[2]], [u[1], v[1]], [u[0], v[0]], **style)
        ax.scatter([v[2] for v in G], [v[1] for v in G], [v[0] for v in G], s=50,
                   c=NODE, edgecolors="white", linewidths=1.2, depthshade=False)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("x3")
        ax.set_ylabel("x2")
        ax.set_zlabel("x1 (layer)")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.view_init(elev=20, azim=-60)
        for j, h in enumerate(layers):
            lax = fig.add_subplot(grid[1, col * L + j])
            for (u, v), style in lines:
                if u[0] == h == v[0]:
                    lax.plot([u[2], v[2]], [-u[1], -v[1]], **style)
            layer = [v for v in G if v[0] == h]
            lax.scatter([v[2] for v in layer], [-v[1] for v in layer], s=40, c=NODE,
                        edgecolors="white", linewidths=1, zorder=3)
            lax.set_aspect("equal")
            lax.set_title(f"layer x1 = {h}", fontsize=10)
            lax.axis("off")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def plot_case(path, G, R, name):
    d = len(next(iter(G)))
    before, after = edges(G), edges(R)
    if set(R) != set(G) or not after <= before:
        raise ValueError(f"{name}: the output is not a subgraph of the input")
    removed = before - after
    panels = [
        (before, set(), ORIGINAL, f"Input ({len(before)} edges)"),
        (after, removed, KEPT, f"Output ({len(after)} edges, {len(removed)} removed)"),
    ]
    fig = figure_2d(G, panels) if d == 2 else figure_3d(G, panels)
    valid, summary = check(G, R)
    fig.suptitle(f"{name}\n{summary}", fontsize=12, fontweight="bold",
                 color=VALID if valid else REMOVED)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return valid


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 plot_tests.py <input.txt> <output.txt>")
    inputs, outputs = read_cases(sys.argv[1]), read_cases(sys.argv[2])
    if len(inputs) != len(outputs):
        sys.exit(f"{sys.argv[1]} has {len(inputs)} cases but {sys.argv[2]} has "
                 f"{len(outputs)}")
    stem = os.path.splitext(os.path.basename(sys.argv[2]))[0]
    stem = stem[:-len("_output")] if stem.endswith("_output") else stem
    os.makedirs(OUT_DIR, exist_ok=True)
    for i, ((name_in, G), (name_out, R)) in enumerate(zip(inputs, outputs), start=1):
        if R is None:
            print(f"{i:2}. {name_out}: not drawn (skipped by the algorithm)")
            continue
        d = len(next(iter(G)))
        if d not in (2, 3):
            print(f"{i:2}. {name_out}: not drawn ({d} dimensions)")
            continue
        path = os.path.join(OUT_DIR, f"{stem}_{i:02}.png")
        valid = plot_case(path, G, R, name_out)
        print(f"{i:2}. {name_out}: {path} ({'valid' if valid else 'INVALID'})")


if __name__ == "__main__":
    main()
