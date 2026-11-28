"""
Baseline: exact maze refinement by exhaustive search (Section 1 of the report).

Given a connected maze M, find a spanning subgraph R with as few edges as
possible such that
    d_R(u, v) <= d_M(u, v) + 2    for all vertices u, v.

A set S of edges is *removable* if M - S satisfies this. Removing edges never
shortens a distance, so every subset of a removable set is removable, and every
removable set can be built one edge at a time, in index order, through
removable sets only. The search extends only removable sets, cuts a branch
that cannot beat the best set found so far, and stops once the best set has
|E| - |V| + 1 edges, the most any connected subgraph allows.

Time: one O(|V|(|V| + |E|)) check per extension tried, so exponential in the
number of edges. For small mazes only.

Usage:
    python3 baseline.py [input.txt]          # default: test-input/test.txt

Writes test-output/<input>_<algorithm>_output.txt (the refined graphs, in the
input format) and test-output/<input>_runtime_baseline.csv (the timings).
"""

import ast
import csv
import os
import sys
import time
from collections import deque

INPUT = os.path.join("test-input", "test.txt")
OUTPUT_DIR = "test-output"
PROGRAM = "baseline"

# The exhaustive search is only run on the cases whose exact optimum appears
# in the report (at most 40 edges, the full 5 x 5 grid). Larger cases are
# listed as skipped: the search would not finish in reasonable time.
MAX_EDGES = 40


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
# Exact search
# ---------------------------------------------------------------------------

def refine_exact(G):
    """
    Refine a maze optimally. Works in any dimension.

    G:       connected maze as an adjacency list {vertex: [neighbours]}
    returns: R as an adjacency list with the fewest edges (G is not modified)
    """
    if not G:
        return {}
    verts, adj = to_indexed(G)
    n = len(verts)
    edges = [(u, w) for u in range(n) for w in adj[u] if u < w]   # sorted order
    dist_m = [bfs(adj, s) for s in range(n)]
    if min(dist_m[0]) < 0:
        raise ValueError("maze must be connected")
    c = len(edges) - n + 1                     # at most c edges can be removed
    R = [set(x) for x in adj]

    def check():
        """Does the current R satisfy the +2 condition for every pair?"""
        for s in range(n):
            row = bfs(R, s)
            if any(r < 0 or r > m + 2 for m, r in zip(dist_m[s], row)):
                return False
        return True

    best, chosen = [], []

    def extend(start):
        nonlocal best
        if len(chosen) > len(best):
            best = chosen[:]
        for j in range(start, len(edges)):
            if len(best) == c:                                  # cut-off 1
                return
            if len(chosen) + len(edges) - j <= len(best):       # cut-off 2
                return
            a, b = edges[j]
            R[a].remove(b)
            R[b].remove(a)
            if check():
                chosen.append(edges[j])
                extend(j + 1)
                chosen.pop()
            R[a].add(b)
            R[b].add(a)

    extend(0)
    removed = {(verts[a], verts[b]) for a, b in best}
    removed |= {(w, v) for v, w in removed}
    return {v: [w for w in G[v] if (v, w) not in removed] for v in G}


# ---------------------------------------------------------------------------
# Main: read the test cases, run, verify, print and save the timings
# ---------------------------------------------------------------------------

ALGORITHMS = [("exact", refine_exact, lambda G: edge_count(G) <= MAX_EDGES)]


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
