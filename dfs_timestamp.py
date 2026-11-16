"""
Graph-traversal timestamp based maze refinement.

Problem: given a maze M (connected subgraph of the n x m grid), find a
subgraph R with few edges such that d_R(u, v) <= d_M(u, v) + 2 for all u, v.

Idea
1. One iterative DFS from a root assigns every vertex a discovery time
   disc[v] and a finish time fin[v] and gives a spanning tree T of M.
   Keeping T in R keeps R connected, so only non-tree edges are removed.

2. Parenthesis theorem: in an undirected DFS every non-tree edge is a back
   edge joining an ancestor to a descendant, and timestamps test this in O(1):
       a is an ancestor of b  <=>  disc[a] < disc[b] and fin[b] < fin[a]
   Removing back edge (a, b) forces d_R(a, b) up to at most the tree path
   length depth[b] - depth[a]. Edges closing short fundamental cycles stretch
   distances the least, so they are tried first.

3. BFS layers prune the validity check. Removing edge (a, b) can change
   distances from a source s only if the edge lies on a shortest path from
   s, i.e. only if |d_R(s, a) - d_R(s, b)| = 1. For every other source the
   BFS row is unchanged, so only the affected rows are recomputed.

4. Monotonicity: removing edges never decreases distances, so an edge that
   cannot be removed now can never be removed later. One pass over the back
   edges therefore gives a maximal (not necessarily minimum) removal set.

Complexity: DFS O(V + E). APSP once O(V(V + E)). Each of the E - V + 1 back
edges costs O(k(V + E)), where k is the number of affected sources (k <= V).
"""

import itertools
import os
import random
import time
from collections import deque

import matplotlib.pyplot as plt
import networkx as nx

from fasterAlgo import Maze, grid_graph


# --------------------------------------------------------------------------
# Traversal with timestamps
# --------------------------------------------------------------------------

def dfs_timestamps(G, root):
    """Iterative DFS. Returns disc, fin, parent, depth dictionaries."""
    clock = 0
    disc, fin = {root: clock}, {}
    parent, depth = {root: None}, {root: 0}
    clock += 1
    stack = [(root, iter(sorted(G[root])))]
    while stack:
        u, neighbours = stack[-1]
        for v in neighbours:
            if v not in disc:              # tree edge (u, v)
                parent[v] = u
                depth[v] = depth[u] + 1
                disc[v] = clock
                clock += 1
                stack.append((v, iter(sorted(G[v]))))
                break
        else:                              # every neighbour of u examined
            fin[u] = clock
            clock += 1
            stack.pop()
    return disc, fin, parent, depth


def is_ancestor(a, b, disc, fin):
    """Parenthesis theorem: interval [disc[b], fin[b]] nested in [disc[a], fin[a]]."""
    return disc[a] < disc[b] and fin[b] < fin[a]


def bfs_distances(G, s):
    """Single-source BFS distances (unweighted)."""
    dist = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        for v in G[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def classify_edges(M, disc, fin, parent, depth):
    """Split edges into tree edges and back edges (ancestor, descendant, cycle_len)."""
    tree = {frozenset((v, p)) for v, p in parent.items() if p is not None}
    back = []
    for a, b in M.edges():
        if frozenset((a, b)) in tree:
            continue
        if disc[a] > disc[b]:              # orient so that a is the ancestor
            a, b = b, a
        assert is_ancestor(a, b, disc, fin), "non-tree edge must be a back edge"
        back.append((depth[b] - depth[a] + 1, a, b))
    back.sort()                            # shortest fundamental cycles first
    return tree, back


# --------------------------------------------------------------------------
# Refinement
# --------------------------------------------------------------------------

def dfs_timestamp_refinement(maze: Maze, root=None):
    """
    Returns (refined_maze, stats) where stats has keys
    removed, back_edges, bfs_runs, timestamps.
    """
    M = maze.graph
    if root is None:
        root = min(M.nodes())
    disc, fin, parent, depth = dfs_timestamps(M, root)
    if len(disc) != M.number_of_nodes():
        raise ValueError("maze must be connected")

    _, back_edges = classify_edges(M, disc, fin, parent, depth)

    dM = {s: bfs_distances(M, s) for s in M}
    dR = {s: dict(row) for s, row in dM.items()}   # R starts equal to M
    R = M.copy()
    removed, bfs_runs = 0, len(dM)

    for _, a, b in back_edges:
        affected = [s for s in R if abs(dR[s][a] - dR[s][b]) == 1]
        R.remove_edge(a, b)
        new_rows, ok = {}, True
        for s in affected:
            row = bfs_distances(R, s)
            bfs_runs += 1
            if any(row[v] > dM[s][v] + 2 for v in row):
                ok = False
                break
            new_rows[s] = row
        if ok:
            dR.update(new_rows)
            removed += 1
        else:
            R.add_edge(a, b)

    stats = {
        "removed": removed,
        "back_edges": len(back_edges),
        "bfs_runs": bfs_runs,
        "timestamps": {v: (disc[v], fin[v]) for v in M},
    }
    return Maze(R), stats


# --------------------------------------------------------------------------
# Test helpers
# --------------------------------------------------------------------------

def random_maze(n, m, p_extra=0.4, seed=None):
    """Random connected subgraph of the n x m grid: random spanning tree + extra edges."""
    rng = random.Random(seed)
    full = grid_graph(n, m, [])
    for r in range(1, n + 1):
        for c in range(1, m + 1):
            if c < m:
                full.add_edge((r, c), (r, c + 1))
            if r < n:
                full.add_edge((r, c), (r + 1, c))
    all_edges = list(full.edges())
    rng.shuffle(all_edges)

    uf = {v: v for v in full.nodes()}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    chosen = []
    for a, b in all_edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[ra] = rb
            chosen.append((a, b))
        elif rng.random() < p_extra:
            chosen.append((a, b))
    return Maze(grid_graph(n, m, chosen))


def optimum_edges(maze: Maze):
    """Exact minimum by exhaustive search over removable edge subsets (tiny mazes only)."""
    M = maze.graph
    edges = list(M.edges())
    k_max = len(edges) - (M.number_of_nodes() - 1)
    for k in range(k_max, -1, -1):
        for drop in itertools.combinations(edges, k):
            R = M.copy()
            R.remove_edges_from(drop)
            if maze.check(Maze(R)):
                return len(edges) - k
    return len(edges)


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def visualize_before_after(original_maze: Maze, refined_maze: Maze, title_prefix=""):
    """
    Side-by-side graphs of the original and refined mazes (same style as
    baseline.py). Removed back edges are drawn dashed red on the right.
    """
    M, R = original_maze.graph, refined_maze.graph
    removed = [e for e in M.edges() if not R.has_edge(*e)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    pos = {(r, c): (c, -r) for r, c in M.nodes()}

    ax = axes[0]
    ax.set_facecolor("#fafafa")
    nx.draw_networkx_edges(M, pos=pos, ax=ax, edge_color="#94a3b8", width=2.5, alpha=0.8)
    nx.draw_networkx_nodes(M, pos=pos, ax=ax, node_size=120, node_color="#2563eb",
                           edgecolors="white", linewidths=2)
    ax.set_aspect("equal")
    ax.set_title(f"{title_prefix}Original Maze\n({M.number_of_edges()} edges)",
                 fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")

    ax = axes[1]
    ax.set_facecolor("#fafafa")
    nx.draw_networkx_edges(R, pos=pos, ax=ax, edge_color="#10b981", width=2.5, alpha=0.8)
    if removed:
        nx.draw_networkx_edges(M, pos=pos, ax=ax, edgelist=removed, edge_color="#ef4444",
                               width=2, alpha=0.7, style="dashed")
    nx.draw_networkx_nodes(R, pos=pos, ax=ax, node_size=120, node_color="#2563eb",
                           edgecolors="white", linewidths=2)
    ax.set_aspect("equal")
    ax.set_title(f"Refined Maze (DFS Timestamp)\n({R.number_of_edges()} edges, "
                 f"-{len(removed)} removed, dashed red)",
                 fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")

    plt.tight_layout()
    return fig


def save_before_after(original_maze, refined_maze, title_prefix, filename):
    fig = visualize_before_after(original_maze, refined_maze, title_prefix)
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Visualization saved to: {filename}")


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

M_3x3 = [
    ((1, 1), (2, 1)), ((1, 2), (2, 2)), ((1, 3), (2, 3)),
    ((2, 1), (2, 2)), ((2, 2), (2, 3)),
    ((2, 1), (3, 1)), ((2, 2), (3, 2)),
    ((3, 1), (3, 2)), ((3, 2), (3, 3)),
]
E_5x5 = [
    ((1, 1), (2, 1)), ((1, 2), (2, 2)), ((1, 3), (2, 3)), ((1, 4), (2, 4)), ((1, 5), (2, 5)),
    ((2, 1), (2, 2)), ((2, 2), (2, 3)), ((2, 3), (2, 4)), ((2, 4), (2, 5)),
    ((2, 1), (3, 1)), ((2, 3), (3, 3)), ((2, 5), (3, 5)),
    ((3, 1), (3, 2)), ((3, 2), (3, 3)), ((3, 3), (3, 4)), ((3, 4), (3, 5)),
    ((3, 1), (4, 1)), ((3, 3), (4, 3)), ((3, 5), (4, 5)),
    ((4, 1), (4, 2)), ((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)),
    ((4, 2), (5, 2)), ((4, 4), (5, 4)),
    ((5, 1), (5, 2)), ((5, 2), (5, 3)), ((5, 3), (5, 4)), ((5, 4), (5, 5)),
]


def run_demo():
    for name, maze in [("3x3", Maze(grid_graph(3, 3, M_3x3))),
                       ("5x5", Maze(grid_graph(5, 5, E_5x5))),
                       ("10x10", random_maze(10, 10, seed=1))]:
        t0 = time.time()
        R, st = dfs_timestamp_refinement(maze)
        dt = time.time() - t0
        print(f"[{name}] edges {maze.graph.number_of_edges()} -> {R.graph.number_of_edges()} "
              f"(removed {st['removed']} of {st['back_edges']} back edges), "
              f"valid={maze.check(R)}, BFS runs={st['bfs_runs']}, time={dt:.4f}s")
        label = name.replace("x", "\u00d7")
        save_before_after(maze, R, f"{label} Example - DFS Timestamp - ",
                          f"dfs_timestamp_{name}_result.png")
    print("  3x3 timestamps (disc, fin):",
          dfs_timestamp_refinement(Maze(grid_graph(3, 3, M_3x3)))[1]["timestamps"])


def run_random_tests(trials=50):
    valid, optimal = 0, 0
    for seed in range(trials):
        maze = random_maze(3, 4, seed=seed)
        R, _ = dfs_timestamp_refinement(maze)
        valid += maze.check(R)
        optimal += R.graph.number_of_edges() == optimum_edges(maze)
    print(f"Random 3x4: {valid}/{trials} valid, {optimal}/{trials} match exact optimum")


def run_scaling():
    for n in (10, 20):                     # 30x30 works too but takes ~45 s
        maze = random_maze(n, n, seed=1)
        t0 = time.time()
        R, st = dfs_timestamp_refinement(maze)
        dt = time.time() - t0
        print(f"[{n}x{n}] edges {maze.graph.number_of_edges()} -> {R.graph.number_of_edges()}, "
              f"BFS runs={st['bfs_runs']} (naive would be {(st['back_edges'] + 1) * n * n}), "
              f"time={dt:.3f}s, valid={maze.check(R)}")


if __name__ == "__main__":
    run_demo()
    run_random_tests()
    run_scaling()
