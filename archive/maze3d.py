"""
3D maze refinement: a small sample case with visualizations.

A 3D maze of size n x m x l is a connected subgraph of the n x m x l grid
graph; nodes are 1-indexed (x, y, z). The refinement problem is unchanged:
find a minimum-edge subgraph R with d_R(u, v) <= d_M(u, v) + 2 for all u, v.

Two observations carried over from 2D:
* Only edges on a unit square (a face of a unit cube) can be removed: a
  removed edge uv needs a u-v path of length <= 3 in R - uv, and in a grid
  graph the only cycles of length <= 4 are unit squares.
* At most E - V + 1 edges can be removed (R must stay connected). In 3D
  E can approach 3V, so the 2D bound floor(E/2) used in baseline.py is no
  longer a valid starting point for exhaustive search.

Run:  python maze3d.py
Outputs: maze3d_sample_3d.png, maze3d_sample_layers.png
"""

import itertools
import os
import random
import time

import matplotlib.pyplot as plt
import networkx as nx

from fasterAlgo import Maze

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# 3D grids and random mazes
# --------------------------------------------------------------------------

def full_grid3d(n, m, l):
    """Complete n x m x l grid graph with nodes (x, y, z)."""
    G = nx.Graph()
    for x, y, z in itertools.product(range(1, n + 1), range(1, m + 1), range(1, l + 1)):
        G.add_node((x, y, z))
        if x < n:
            G.add_edge((x, y, z), (x + 1, y, z))
        if y < m:
            G.add_edge((x, y, z), (x, y + 1, z))
        if z < l:
            G.add_edge((x, y, z), (x, y, z + 1))
    return G


def random_maze3d(n, m, l, p_extra=0.35, seed=None):
    """Random spanning tree of the 3D grid plus each other edge with prob. p_extra."""
    rng = random.Random(seed)
    full = full_grid3d(n, m, l)
    edges = list(full.edges())
    rng.shuffle(edges)
    parent = {v: v for v in full}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    G = nx.Graph()
    G.add_nodes_from(full)
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            G.add_edge(a, b)
        elif rng.random() < p_extra:
            G.add_edge(a, b)
    return Maze(G)


def square_edges(G):
    """Edges of G lying on some unit square (4-cycle) of G: the only removable ones."""
    cand = set()
    for u, v in G.edges():
        d = tuple(b - a for a, b in zip(u, v))           # unit direction of uv
        for axis in range(3):
            if d[axis] != 0:
                continue
            for s in (1, -1):
                off = tuple(s if i == axis else 0 for i in range(3))
                u2 = tuple(a + o for a, o in zip(u, off))
                v2 = tuple(a + o for a, o in zip(v, off))
                if G.has_edge(u, u2) and G.has_edge(u2, v2) and G.has_edge(v2, v):
                    cand.add(frozenset((u, v)))
    return [tuple(e) for e in cand]


# --------------------------------------------------------------------------
# Refinement
# --------------------------------------------------------------------------

def greedy_refine(maze: Maze):
    """Single-pass greedy over square edges (valid by monotonicity of distances)."""
    R = maze.graph.copy()
    for u, v in sorted(square_edges(maze.graph)):
        R.remove_edge(u, v)
        if not maze.check(Maze(R)):
            R.add_edge(u, v)
    return Maze(R)


def exact_refine(maze: Maze):
    """Exhaustive search over subsets of square edges, largest first (tiny mazes only)."""
    M = maze.graph
    cand = sorted(square_edges(M))
    k_max = min(len(cand), M.number_of_edges() - M.number_of_nodes() + 1)
    tests = 0
    for k in range(k_max, -1, -1):
        for drop in itertools.combinations(cand, k):
            tests += 1
            R = M.copy()
            R.remove_edges_from(drop)
            if maze.check(Maze(R)):
                return Maze(R), tests
    return Maze(M.copy()), tests


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

def _removed(M, R):
    return [e for e in M.edges() if not R.has_edge(*e)]


def draw_3d(ax, M, R, title, refined):
    """3D view; refined panel shows kept edges green and removed edges dashed red."""
    G = R if refined else M
    color = "#10b981" if refined else "#94a3b8"
    for u, v in G.edges():
        ax.plot(*zip(u, v), color=color, lw=2.5, alpha=0.9)
    if refined:
        for u, v in _removed(M, R):
            ax.plot(*zip(u, v), color="#ef4444", lw=2, ls="--", alpha=0.8)
    xs, ys, zs = zip(*M.nodes())
    ax.scatter(xs, ys, zs, s=60, c="#2563eb", edgecolors="white", linewidths=1.5, depthshade=False)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z (layer)")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.view_init(elev=22, azim=-58)


def draw_layer(ax, M, R, z, refined, title=None):
    """
    One z-layer as a 2D grid. In-layer edges are lines; an edge to another
    layer is a ring around the node (grey/green kept, dashed red removed).
    """
    G = R if refined else M
    color = "#10b981" if refined else "#94a3b8"
    pos = lambda v: (v[1], -v[0])
    removed = set(map(frozenset, _removed(M, R))) if refined else set()

    for u, v in M.edges():
        if u[2] != z or v[2] != z:
            continue
        (x1, y1), (x2, y2) = pos(u), pos(v)
        if G.has_edge(u, v):
            ax.plot([x1, x2], [y1, y2], color=color, lw=3, alpha=0.9)
        elif frozenset((u, v)) in removed:
            ax.plot([x1, x2], [y1, y2], color="#ef4444", lw=2.2, ls="--", alpha=0.85)

    layer = [v for v in M if v[2] == z]
    for v in layer:
        for w in M[v]:
            if w[2] == z:
                continue
            x, y = pos(v)
            gone = frozenset((v, w)) in removed
            ring = plt.Circle((x, y), 0.17 if w[2] > z else 0.25, fill=False,
                              lw=2.2, ls="--" if gone else "-",
                              ec="#ef4444" if gone else color, zorder=2)
            ax.add_patch(ring)
    ax.scatter(*zip(*[pos(v) for v in layer]), s=70, c="#2563eb",
               edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_title(title or f"layer z={z}", fontsize=12, fontweight="bold")
    ax.set_xlim(0.5, max(y for _, y, _ in M) + 0.5)
    ax.set_ylim(-max(x for x, _, _ in M) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def save_figures(maze, refined, prefix, label):
    M, R = maze.graph, refined.graph
    k = len(_removed(M, R))
    t_orig = f"{label} Original Maze\n({M.number_of_edges()} edges)"
    t_ref = f"Refined Maze\n({R.number_of_edges()} edges, -{k} removed, dashed red)"

    fig = plt.figure(figsize=(16, 7), dpi=100)
    fig.patch.set_facecolor("white")
    draw_3d(fig.add_subplot(1, 2, 1, projection="3d"), M, R, t_orig, refined=False)
    draw_3d(fig.add_subplot(1, 2, 2, projection="3d"), M, R, t_ref, refined=True)
    plt.tight_layout()
    f1 = f"{prefix}_3d.png"
    fig.savefig(os.path.join(OUT_DIR, f1), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    layers = sorted({v[2] for v in M})
    fig, axes = plt.subplots(2, len(layers), figsize=(4.5 * len(layers) + 1, 9), dpi=100,
                             squeeze=False)
    fig.patch.set_facecolor("white")
    for j, z in enumerate(layers):
        draw_layer(axes[0][j], M, R, z, refined=False, title=f"Original, layer z={z}")
        draw_layer(axes[1][j], M, R, z, refined=True, title=f"Refined, layer z={z}")
    fig.suptitle(f"{t_orig.splitlines()[0]} ({M.number_of_edges()} edges)  \u2192  "
                 f"refined ({R.number_of_edges()} edges, -{k} removed)",
                 fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, "Lines: edges within a layer.  Rings: edge to the layer above "
             "(small) or below (large).  Dashed red: removed.",
             ha="center", fontsize=10, color="#475569")
    plt.tight_layout(rect=(0, 0.03, 1, 0.96))
    f2 = f"{prefix}_layers.png"
    fig.savefig(os.path.join(OUT_DIR, f2), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f1, f2


# --------------------------------------------------------------------------
# Sample case
# --------------------------------------------------------------------------

def run_sample(n=3, m=3, l=2, seed=7):
    maze = random_maze3d(n, m, l, seed=seed)
    M = maze.graph
    V, E = M.number_of_nodes(), M.number_of_edges()
    cand = square_edges(M)
    print(f"Sample 3D maze {n}x{m}x{l} (seed {seed}): V={V}, E={E}, "
          f"cyclomatic number E-V+1={E - V + 1}, square edges={len(cand)}")
    print("Edges:", sorted(tuple(sorted(e)) for e in M.edges()))

    t0 = time.time()
    G = greedy_refine(maze)
    tg = time.time() - t0
    t0 = time.time()
    X, tests = exact_refine(maze)
    tx = time.time() - t0
    print(f"Greedy (single pass): {E} -> {G.graph.number_of_edges()} edges, "
          f"valid={maze.check(G)}, {tg:.3f}s")
    print(f"Exact (square edges only): {E} -> {X.graph.number_of_edges()} edges, "
          f"valid={maze.check(X)}, {tests} subsets tested, {tx:.2f}s")
    print("Removed by exact:", sorted(tuple(sorted(e)) for e in _removed(M, X.graph)))

    for f in save_figures(maze, X, "maze3d_sample", f"{n}×{m}×{l} 3D Example -"):
        print(f"Visualization saved to: {f}")


if __name__ == "__main__":
    run_sample()
