"""
Random mazes in [n]^d (n >= 3, d >= 2): how much can be removed, and how long
does it take?   Writes random_maze_results.csv (one row per maze).

A random maze is the recipe used in archive/dfs_timestamp.py, extended to d
dimensions: a uniformly shuffled Kruskal spanning tree of the full grid, plus
every other grid edge independently with probability P_EXTRA.

Methods (same greedy test as dimension_experiment.py)
  dfs     the algorithm of baseline.py / fasterAlgo.py
  random  every edge a candidate, in random order
Timing
  dfs_seconds   the numpy implementation in dimension_experiment.py
  repo_seconds  baseline.py (d = 2) or fasterAlgo.py (d = 3), whose output is
                also checked to equal dfs
"""

import csv
import os
import random
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one core per maze, for fair timing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from baseline import refine_2d
from dimension_experiment import CASES, Graph, dfs_back_edges, edges, greedy, grid, verify
from fasterAlgo import refine_3d

P_EXTRA = 0.4
SEEDS = 3
WORKERS = 5          # performance cores on the machine used; timings are per maze


def random_maze(n, d, seed):
    """Adjacency lists of a random maze on [n]^d, and its coordinates."""
    full, coords = grid(n, d)
    E = edges(full)
    rng = random.Random(seed)
    rng.shuffle(E)
    parent = list(range(len(full)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    adj = [[] for _ in full]
    for u, v in E:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
        elif rng.random() >= P_EXTRA:
            continue
        adj[u].append(v)
        adj[v].append(u)
    return [sorted(x) for x in adj], coords


def maze_distances(adj):
    """All-pairs distances in the maze (not Manhattan: walls make detours)."""
    g, V = Graph(adj), len(adj)
    big = np.full((1, V), 32000, dtype=np.int16)
    rows = [g.bfs(np.arange(s, min(s + 256, V)), np.repeat(big, min(256, V - s), 0))
            for s in range(0, V, 256)]
    return np.concatenate(rows)


def run_repo(adj, coords, d):
    """Time baseline.py / fasterAlgo.py and return the edges it removed."""
    t = [tuple(int(x) + 1 for x in c) for c in coords]
    G = {t[i]: [t[j] for j in a] for i, a in enumerate(adj)}
    start = time.time()
    R = (refine_2d if d == 2 else refine_3d)(G)
    seconds = time.time() - start
    index = {v: i for i, v in enumerate(t)}
    removed = {(min(index[u], index[v]), max(index[u], index[v]))
               for u in G for v in G[u] if v not in R[u]}
    return removed, seconds


def run(n, d, seed):
    adj, coords = random_maze(n, d, seed)
    D, E, V = maze_distances(adj), edges(adj), len(adj)
    start = time.time()
    dfs = greedy(adj, D, dfs_back_edges(adj))
    t_dfs = time.time() - start
    order = E[:]
    random.Random(1000 + seed).shuffle(order)
    rnd = greedy(adj, D, order)
    dfs = [(min(e), max(e)) for e in dfs]
    rnd = [(min(e), max(e)) for e in rnd]
    valid = verify(adj, D, dfs) and verify(adj, D, rnd)
    row = dict(d=d, n=n, seed=seed, V=V, E=len(E), tree=len(E) - V + 1,
               dfs=len(dfs), random=len(rnd), valid=valid,
               dfs_seconds=round(t_dfs, 3), repo_seconds="", repo_matches="")
    if d in (2, 3):
        removed, seconds = run_repo(adj, coords, d)
        row.update(repo_seconds=round(seconds, 3), repo_matches=removed == set(dfs))
    return row


FIELDS = ["d", "n", "seed", "V", "E", "tree", "dfs", "random", "valid",
          "dfs_seconds", "repo_seconds", "repo_matches"]


def finished():
    """Mazes already in the results file, so an interrupted sweep can resume."""
    try:
        with open("random_maze_results.csv", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def run_case(args):
    return run(*args)


if __name__ == "__main__":
    done = finished()
    have = {(int(r["n"]), int(r["d"]), int(r["seed"])) for r in done}
    todo = [(n, d, s) for n, d in CASES for s in range(SEEDS) if (n, d, s) not in have]
    todo.sort(key=lambda c: -(c[0] ** c[1]) * c[1])     # largest first, for load balance
    with open("random_maze_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(done)
        f.flush()
        with Pool(WORKERS) as pool:
            for row in pool.imap_unordered(run_case, todo):
                w.writerow(row)
                f.flush()
                print(row, flush=True)
