"""
Highway refinement of the complete grid [n]^d.

Vertices are d-tuples with coordinates in 1..n; two vertices are adjacent when
they differ by exactly 1 in exactly one coordinate.

1. Axis 1 (coordinate 0 here) is the *elevator* axis. Layer h is the set of
   vertices with x_1 = h.
2. Choose highway layers H = {2, 5, 8, ...}, plus n when n = 1 (mod 3). Every
   layer is a highway or next to one, and |H| = ceil(n / 3).
3. Keep every elevator edge. Keep an edge along any other axis only if it lies
   in a highway layer. Remove the rest.

Every pair then satisfies d_R(u, v) <= d_G(u, v) + 2 (Theorem "Highway
layers" in the report): step on to the nearest highway layer (at most 1 extra
step), ride it, and step off (at most 1 extra step).

Removed: floor(2n/3) * (d-1) * (n-1) * n^(d-2) edges.   Time: O(|E|).
"""

import itertools
import sys
from collections import deque


def complete_grid(n, d):
    """Adjacency list of [n]^d, vertices as d-tuples, 1-indexed."""
    G = {v: [] for v in itertools.product(range(1, n + 1), repeat=d)}
    for v in G:
        for axis in range(d):
            if v[axis] < n:
                w = v[:axis] + (v[axis] + 1,) + v[axis + 1:]
                G[v].append(w)
                G[w].append(v)
    return G


def highway_layers(n):
    """Layers in 1..n such that every layer is in H or next to a layer in H."""
    H = set(range(2, n + 1, 3))
    if n % 3 == 1:
        H.add(n)
    return H


def refine_highway(G):
    """
    G:       the complete grid [n]^d as an adjacency list (vertices d-tuples)
    returns: the highway refinement as an adjacency list (G is not modified)
    """
    if not G:
        return {}
    n = max(max(v) for v in G)
    H = highway_layers(n)

    def keep(u, w):
        if u[0] != w[0]:              # elevator edge
            return True
        return u[0] in H              # other axis: only inside a highway layer

    return {u: [w for w in G[u] if keep(u, w)] for u in G}


def feasible(G, R):
    """Check d_R(u, v) <= d_G(u, v) + 2 for all pairs, by BFS from every vertex."""
    def bfs(adj, s):
        dist, queue = {s: 0}, deque([s])
        while queue:
            u = queue.popleft()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        return dist

    for s in G:
        dG, dR = bfs(G, s), bfs(R, s)
        if len(dR) != len(G) or any(dR[v] > dG[v] + 2 for v in G):
            return False
    return True


if __name__ == "__main__":
    # python3 highway.py [max_n] [max_d]: check every n in 2..max_n, d in 2..max_d
    max_n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    max_d = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for d in range(2, max_d + 1):
        for n in range(2, max_n + 1):
            G = complete_grid(n, d)
            R = refine_highway(G)
            E = sum(map(len, G.values())) // 2
            removed = E - sum(map(len, R.values())) // 2
            formula = (2 * n // 3) * (d - 1) * (n - 1) * n ** (d - 2)
            ok = feasible(G, R)
            print(f"d={d} n={n}: |E|={E}, removed {removed} "
                  f"(formula {formula}), share {removed / E:.3f}, "
                  f"feasible={ok}")
            assert ok and removed == formula
