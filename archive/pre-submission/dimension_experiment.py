"""
How many edges of the full grid [n]^d (n >= 3, d >= 2) can be removed as d grows, keeping
d_R(u, v) <= d_G(u, v) + 2 for all pairs?   Writes dimension_results.csv.

Methods
  dfs      the algorithm of baseline.py / fasterAlgo.py, for any dimension
  random   same test, but every edge is a candidate, in random order (best of seeds)
  pattern  a construction: split the d axes into k "A" axes and d-k "B" axes.
           Keep all A edges; keep B edges only where the A-coordinates lie in a
           dominating set D of [n]^k. Best k is used.
           Proof of +2: from u, step to (or stay at) an A-position c in D, at
           most 1 away. Do all B moves there, then walk to v's A-position:
           length <= 1 + d_B + (d_A + 1) = d_G(u, v) + 2.
  tree     upper bound: a connected graph keeps at least V-1 edges
"""

import csv
import itertools
import random
import time

import numpy as np

SEEDS = 3


def grid(n, d):
    """Adjacency lists (vertex ids in lexicographic order) and coordinates."""
    coords = list(itertools.product(range(n), repeat=d))
    index = {v: i for i, v in enumerate(coords)}
    adj = [[] for _ in coords]
    for v, i in index.items():
        for a in range(d):
            for s in (-1, 1):
                w = v[:a] + (v[a] + s,) + v[a + 1:]
                if w in index:
                    adj[i].append(index[w])
    return [sorted(x) for x in adj], np.array(coords)


def distances(coords):
    """Full-grid distances are Manhattan distances."""
    V = len(coords)
    D = np.zeros((V, V), dtype=np.int16)
    for a in range(coords.shape[1]):
        c = coords[:, a].astype(np.int16)
        D += np.abs(c[:, None] - c[None, :])
    return D


class Graph:
    """Padded neighbour table; the slot V is an always-empty dummy vertex."""

    def __init__(self, adj):
        self.V = len(adj)
        self.nbr = np.full((self.V, max(map(len, adj))), self.V)
        for i, x in enumerate(adj):
            self.nbr[i, :len(x)] = x

    def remove(self, u, v):
        for a, b in ((u, v), (v, u)):
            self.nbr[a, list(self.nbr[a]).index(b)] = self.V

    def add(self, u, v):
        for a, b in ((u, v), (v, u)):
            self.nbr[a, list(self.nbr[a]).index(self.V)] = b

    def bfs(self, sources, limit):
        """Rows of distances, or None as soon as some d(s, v) > limit[s, v]."""
        k = len(sources)
        dist = np.full((k, self.V), -1, dtype=np.int16)
        front = np.zeros((k, self.V + 1), dtype=bool)
        front[np.arange(k), sources] = True
        dist[np.arange(k), sources] = 0
        level = 0
        while True:
            level += 1
            reach = np.zeros((k, self.V), dtype=bool)
            for col in self.nbr.T:
                reach |= front[:, col]
            reach &= dist < 0
            if not reach.any():
                return dist if (dist >= 0).all() else None
            dist[reach] = level
            if (((dist < 0) & (limit <= level)) | (reach & (limit < level))).any():
                return None
            front[:, :-1] = reach


def greedy(adj, D, candidates):
    """Single pass over candidates. Returns the removed edges."""
    g, cur, limit, removed = Graph(adj), D.copy(), D + 2, []
    for u, v in candidates:
        affected = np.flatnonzero(np.abs(cur[:, u] - cur[:, v]) == 1)
        affected = affected[np.argsort(np.minimum(D[affected, u], D[affected, v]),
                                       kind="stable")]   # near sources fail first
        g.remove(u, v)
        rows, ok, start, size = [], True, 0, 8
        while start < len(affected):
            part = affected[start:start + size]
            r = g.bfs(part, limit[part])
            if r is None:
                ok = False
                break
            rows.append(r)
            start, size = start + size, min(size * 4, 256)
        if ok:
            cur[affected] = np.concatenate(rows)
            removed.append((u, v))
        else:
            g.add(u, v)
    return removed


def dfs_back_edges(adj):
    """Candidate order of baseline.py."""
    disc, parent, depth = {0: 0}, {0: None}, {0: 0}
    stack = [(0, iter(adj[0]))]
    while stack:
        u, it = stack[-1]
        for v in it:
            if v not in disc:
                disc[v], parent[v], depth[v] = len(disc), u, depth[u] + 1
                stack.append((v, iter(adj[v])))
                break
        else:
            stack.pop()
    return [(a, b) for _, a, b in sorted(
        (depth[b] - depth[a] + 1, a, b) for a in range(len(adj)) for b in adj[a]
        if disc[a] < disc[b] and parent[b] != a)]


def edges(adj):
    return [(u, v) for u in range(len(adj)) for v in adj[u] if u < v]


def dominating_set(n, k, tries=200):
    """Small dominating set of [n]^k by randomized greedy (not proven minimum)."""
    adj, _ = grid(n, k)
    closed = [set(x) | {i} for i, x in enumerate(adj)]
    best, rng = None, random.Random(0)
    for _ in range(tries):
        left, D = set(range(len(adj))), set()
        while left:
            gain = [len(c & left) for c in closed]
            top = max(gain)
            c = rng.choice([i for i, x in enumerate(gain) if x == top])
            D.add(c)
            left -= closed[c]
        if best is None or len(D) < len(best):
            best = D
    return best


def pattern(n, d):
    """(k, removed edges) for the best split."""
    adj, coords = grid(n, d)
    E, best = edges(adj), None
    for k in range(1, d):
        if n ** k > 300:
            break
        D = dominating_set(n, k)
        in_D = np.zeros(len(adj), dtype=bool)
        code = np.zeros(len(adj), dtype=int)
        for a in range(k):
            code = code * n + coords[:, a]
        in_D = np.isin(code, list(D))
        # an edge is a B edge iff its A-code is equal at both ends
        rem = [(u, v) for u, v in E if code[u] == code[v] and not in_D[u]]
        if best is None or len(rem) > len(best[1]):
            best = (k, rem)
    return best


def verify(adj, D, removed):
    """Independent all-pairs check (no early exit, no incremental state)."""
    gone = set(removed)
    for s in range(len(adj)):
        dist, layer = {s: 0}, [s]
        while layer:
            nxt = []
            for u in layer:
                for v in adj[u]:
                    if (min(u, v), max(u, v)) not in gone and v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            layer = nxt
        if len(dist) < len(adj) or any(x > D[s, v] + 2 for v, x in dist.items()):
            return False
    return True


def run(n, d):
    adj, coords = grid(n, d)
    D, E, V = distances(coords), edges(adj), len(adj)
    t = time.time()
    out = {"dfs": greedy(adj, D, dfs_back_edges(adj))}
    t_dfs = time.time() - t
    counts = []
    for s in range(SEEDS):
        order = E[:]
        random.Random(s).shuffle(order)
        r = greedy(adj, D, order)
        counts.append(len(r))
        out["random"] = max(out.get("random", []), r, key=len)
    k, out["pattern"] = pattern(n, d)
    norm = {m: [(min(e), max(e)) for e in r] for m, r in out.items()}
    valid = all(verify(adj, D, r) for r in norm.values())
    return dict(d=d, n=n, V=V, E=len(E), dfs=len(out["dfs"]),
                random_min=min(counts), random_max=max(counts),
                pattern=len(out["pattern"]), pattern_k=k, tree=len(E) - V + 1,
                valid=valid, dfs_seconds=round(t_dfs, 1))


CASES = ([(n, 2) for n in (3, 4, 5, 6, 8, 10, 15, 20, 25)]
         + [(n, 3) for n in (3, 4, 5, 6, 7, 8)]
         + [(n, 4) for n in (3, 4, 5)]
         + [(3, 5), (3, 6)])


def run_pattern_only(n, d):
    """Construction alone, for grids too large for greedy."""
    adj, coords = grid(n, d)
    k, rem = pattern(n, d)
    E, V = len(edges(adj)), len(adj)
    return dict(d=d, n=n, V=V, E=E, pattern=len(rem), pattern_k=k, tree=E - V + 1,
                valid=verify(adj, distances(coords), rem))


PATTERN_ONLY = [(4, 5), (3, 7), (6, 4), (5, 5), (4, 6)]


def finished():
    """Rows already in the results file, so an interrupted sweep can resume."""
    try:
        with open("dimension_results.csv", newline="") as f:
            return {(int(r["n"]), int(r["d"])): r for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


FIELDS = ["d", "n", "V", "E", "dfs", "random_min", "random_max", "pattern",
          "pattern_k", "tree", "valid", "dfs_seconds"]

if __name__ == "__main__":
    done = finished()
    cases = [(c, run) for c in CASES] + [(c, run_pattern_only) for c in PATTERN_ONLY]
    cases.sort(key=lambda x: (x[1] is run, x[0][0] ** x[0][1] * x[0][1]))
    with open("dimension_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        for (n, d), method in cases:
            row = done.get((n, d)) or method(n, d)
            w.writerow(row)
            f.flush()
            print(row, flush=True)
