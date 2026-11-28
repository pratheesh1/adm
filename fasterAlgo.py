"""
Faster algorithms for maze refinement (Sections 2 and 3 of the report).

All three find a spanning subgraph R of the maze M such that
    d_R(u, v) <= d_M(u, v) + 2    for all vertices u, v.

1. DFS-timestamp heuristic (any connected maze, any dimension).
   One DFS from the smallest vertex records a timestamp, a parent and a depth
   for every vertex. The DFS tree is kept, so R stays connected. Every
   non-tree edge {a, b} is a back edge (CLRS Theorem 22.10); with
   tstamp(a) < tstamp(b), a is an ancestor of b and the edge closes a cycle of
   length depth(b) - depth(a) + 1. Back edges are tried once each, shortest
   cycle first; a deletion is kept only if a full distance check passes.
   Not always optimal. Time O(c |V| (|V| + |E|)) with c = |E| - |V| + 1.

2. Random-order greedy (any connected maze).
   The same one-pass deletion test over all edges in a random order; the
   best of SEEDS orders is kept. Used for comparison (Rand in Table 1).

3. Highway construction (complete grids [n]^d only).
   Axis 1 is the elevator axis. The highway layers are H = {2, 5, 8, ...},
   plus n when n = 1 (mod 3), so every layer is a highway or next to one.
   Keep every edge along axis 1, and an edge along any other axis only if it
   lies in a highway layer. Removes floor(2n/3) (d-1) (n-1) n^(d-2) edges in
   O(|E|) time.

Usage:
    python3 fasterAlgo.py [input.txt]          # default: test-input/test.txt

Writes test-output/<input>_<algorithm>_output.txt (the refined graphs, in the
input format) and test-output/<input>_runtime_fasterAlgo.csv (the timings).
"""

import ast
import csv
import os
import random
import sys
import time
from collections import deque

INPUT = os.path.join("test-input", "test.txt")
OUTPUT_DIR = "test-output"
PROGRAM = "fasterAlgo"
SEEDS = 3                     # random orders tried by the random-order greedy

# The timestamp heuristic and the random-order greedy are run on every case
# whose result appears in the report. The largest grid, [4]^6 with 18432
# edges, has no such result in the report (it would take hours in pure Python)
# and is listed as skipped.
MAX_EDGES_TIMESTAMP = 3000


# ---------------------------------------------------------------------------
# Shared helpers (the same in baseline.py and fasterAlgo.py)
# ---------------------------------------------------------------------------

def read_cases(path):
    """
    Read one test case per line. A case is an adjacency list
    {vertex: [neighbours]} written as a Python literal; vertices are tuples
    such as (row, col). A line starting with '#' names the next case.
    """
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


def to_indexed(G):
    """Vertices in sorted order as 0..n-1, with sorted neighbour lists."""
    verts = sorted(G)
    index = {v: i for i, v in enumerate(verts)}
    adj = [sorted(index[w] for w in G[v]) for v in verts]
    return verts, adj


def bfs(adj, s):
    """Distances from s; unreachable vertices get -1."""
    dist = [-1] * len(adj)
    dist[s] = 0
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for w in adj[u]:
            if dist[w] < 0:
                dist[w] = dist[u] + 1
                queue.append(w)
    return dist


def is_feasible(G, R):
    """Check d_R(u, v) <= d_G(u, v) + 2 for every pair, by BFS from every vertex."""
    verts, adj_g = to_indexed(G)
    index = {v: i for i, v in enumerate(verts)}
    adj_r = [[index[w] for w in R[v]] for v in verts]
    for s in range(len(verts)):
        dg, dr = bfs(adj_g, s), bfs(adj_r, s)
        if any(r < 0 or r > g + 2 for g, r in zip(dg, dr)):
            return False
    return True


def edge_count(G):
    return sum(map(len, G.values())) // 2


# ---------------------------------------------------------------------------
# 1. DFS-timestamp heuristic
# ---------------------------------------------------------------------------

def refine_timestamp(G):
    """
    G:       connected maze as an adjacency list {vertex: [neighbours]}
    returns: a feasible refinement R as an adjacency list (G is not modified)
    """
    if not G:
        return {}
    verts, adj = to_indexed(G)
    n = len(verts)

    # Step 1: iterative DFS from the smallest vertex, neighbours in sorted order.
    tstamp, parent, depth = [-1] * n, [-1] * n, [0] * n
    tstamp[0] = 0
    clock = 1
    stack = [(0, iter(adj[0]))]
    while stack:
        u, neighbours = stack[-1]
        for w in neighbours:
            if tstamp[w] < 0:                          # tree edge (u, w)
                tstamp[w], parent[w], depth[w] = clock, u, depth[u] + 1
                clock += 1
                stack.append((w, iter(adj[w])))
                break
        else:                                          # u is finished
            stack.pop()
    if clock != n:
        raise ValueError("maze must be connected")

    # Step 2: back edges (a = ancestor, b = descendant), shortest cycle first.
    back_edges = sorted(
        (depth[b] - depth[a] + 1, a, b)
        for a in range(n) for b in adj[a]
        if tstamp[a] < tstamp[b] and parent[b] != a
    )

    # Step 3: one pass of tentative deletions, each checked on all pairs.
    R = one_pass(adj, [(a, b) for _, a, b in back_edges])
    return {verts[i]: [verts[w] for w in sorted(R[i])] for i in range(n)}


def one_pass(adj, candidates):
    """
    Try to delete each candidate edge once, in order. A deletion is kept only
    if every distance stays within d_M + 2 (checked by BFS from every source).
    Returns the remaining graph as a list of neighbour sets.
    """
    n = len(adj)
    dist_m = [bfs(adj, s) for s in range(n)]
    R = [set(x) for x in adj]

    def row_ok(s):
        """BFS from s in R, stopping as soon as some distance exceeds d_M + 2."""
        limit = dist_m[s]
        dist = [-1] * n
        dist[s] = 0
        queue = deque([s])
        reached = 1
        while queue:
            u = queue.popleft()
            du = dist[u] + 1
            for w in R[u]:
                if dist[w] < 0:
                    if du > limit[w] + 2:
                        return False
                    dist[w] = du
                    reached += 1
                    queue.append(w)
        return reached == n

    for a, b in candidates:
        R[a].remove(b)
        R[b].remove(a)
        # Sources near the deleted edge fail first, so try them first.
        order = sorted(range(n), key=lambda s: min(dist_m[s][a], dist_m[s][b]))
        if not all(row_ok(s) for s in order):
            R[a].add(b)
            R[b].add(a)
    return R


# ---------------------------------------------------------------------------
# 2. Random-order greedy
# ---------------------------------------------------------------------------

def refine_random(G):
    """
    The same one-pass deletion test, but every edge is a candidate and the
    order is random. Runs SEEDS passes (seeds 0, 1, ...) and keeps the one
    that removes the most edges. Not always optimal; no tree is kept, so the
    check also guards connectivity.
    """
    if not G:
        return {}
    verts, adj = to_indexed(G)
    edges = [(u, w) for u in range(len(adj)) for w in adj[u] if u < w]
    best = None
    for seed in range(SEEDS):
        order = edges[:]
        random.Random(seed).shuffle(order)
        R = one_pass(adj, order)
        if best is None or sum(map(len, R)) < sum(map(len, best)):
            best = R
    return {verts[i]: [verts[w] for w in sorted(best[i])] for i in range(len(adj))}


# ---------------------------------------------------------------------------
# 3. Highway construction
# ---------------------------------------------------------------------------

def complete_grid_size(G):
    """(n, d) if G is the complete grid [n]^d with vertices in 1..n, else None."""
    if not G:
        return None
    d = len(next(iter(G)))
    n = max(max(v) for v in G)
    if (min(min(v) for v in G) != 1 or len(G) != n ** d
            or edge_count(G) != d * (n - 1) * n ** (d - 1)):
        return None
    return n, d


def highway_layers(n):
    """Layers in 1..n such that every layer is in H or next to a layer in H."""
    H = set(range(2, n + 1, 3))
    if n % 3 == 1:
        H.add(n)
    return H


def refine_highway(G):
    """
    G:       the complete grid [n]^d as an adjacency list (vertices are d-tuples)
    returns: the highway refinement as an adjacency list (G is not modified)
    """
    n, _ = complete_grid_size(G)
    H = highway_layers(n)

    def keep(x, y):
        return x[0] != y[0] or x[0] in H     # elevator edge, or in a highway layer

    return {x: [y for y in G[x] if keep(x, y)] for x in G}


# ---------------------------------------------------------------------------
# Main: read the test cases, run, verify, print and save the timings
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("timestamp", refine_timestamp, lambda G: edge_count(G) <= MAX_EDGES_TIMESTAMP),
    ("random", refine_random, lambda G: edge_count(G) <= MAX_EDGES_TIMESTAMP),
    ("highway", refine_highway, lambda G: complete_grid_size(G) is not None),
]


def write_cases(path, results):
    """Write (name, graph) pairs in the input format; a skipped case is None."""
    with open(path, "w") as f:
        for name, R in results:
            f.write(f"# {name}\n")
            if R is None:
                f.write("None\n")
            else:
                R = {v: sorted(R[v]) for v in sorted(R)}
                f.write(repr(R).replace(" ", "") + "\n")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT
    stem = os.path.join(OUTPUT_DIR, os.path.splitext(os.path.basename(path))[0])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows, outputs = [], {label: [] for label, _, _ in ALGORITHMS}
    for name, G in read_cases(path):
        V, E = len(G), edge_count(G)
        print(f"{name}\n  |V| = {V}, |E| = {E}")
        for label, refine, applies in ALGORITHMS:
            if not applies(G):
                print(f"  {label:>9}: skipped")
                outputs[label].append((f"{name} [{label}: skipped]", None))
                continue
            start = time.perf_counter()
            R = refine(G)
            seconds = time.perf_counter() - start
            kept = edge_count(R)
            ok = is_feasible(G, R)
            print(f"  {label:>9}: removed {E - kept:>5}, kept {kept:>5}, "
                  f"feasible {ok}, {seconds:.3f} s")
            outputs[label].append((f"{name} [{label}: removed {E - kept}]", R))
            rows.append(dict(case=name, V=V, E=E, algorithm=label,
                             removed=E - kept, kept=kept, feasible=ok,
                             seconds=round(seconds, 6)))
    print()
    for label, results in outputs.items():
        out = f"{stem}_{label}_output.txt"
        write_cases(out, results)
        print(f"Refined graphs written to {out}")
    out = f"{stem}_runtime_{PROGRAM}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Timings written to {out}")


if __name__ == "__main__":
    main()
