"""
Exact maze refinement by exhaustive search.

Finds a subgraph G' of G with the minimum number of edges such that
    d_G'(u, v) <= d_G(u, v) + 2   for all vertices u, v.

Call a set S of edges *removable* if G - S satisfies the condition.

1. Removing edges never shortens a distance, so every subset of a removable
   set is removable. Hence every removable set {e1 < ... < ek} can be built
   one edge at a time, in index order, through removable sets only.
2. A backtracking search therefore extends a removable set only by edges with
   a larger index, and only while it stays removable. It visits every
   removable set exactly once and keeps the largest one.
3. Bound: a branch that cannot beat the best set found so far is cut, and the
   search stops once it reaches E - V + 1 removed edges, the most any
   connected subgraph allows.

Time: one O(V(V + E)) check per extension tried, at most E per removable set,
so exponential in the number of edges. For small mazes only.
"""

from collections import deque


def refine_exact(G):
    """
    Refine a maze optimally. Works for any dimension.

    G:       connected maze as an adjacency list {vertex: [neighbours]}
    returns: G' as an adjacency list (G is not modified)
    """
    if not G:
        return {}
    edges = sorted((u, v) for u in G for v in G[u] if u < v)

    def bfs(adj, s):
        dist = {s: 0}
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    dist_G = {s: bfs(G, s) for s in G}
    if len(dist_G[min(G)]) != len(G):
        raise ValueError("maze must be connected")
    limit = len(edges) - len(G) + 1          # cyclomatic number of G

    R = {v: set(G[v]) for v in G}

    def feasible():
        """Does the current R satisfy the +2 condition for every pair?"""
        for s in G:
            row = bfs(R, s)
            if len(row) != len(G):
                return False
            if any(row[v] > dist_G[s][v] + 2 for v in G):
                return False
        return True

    best, chosen = [], []

    def extend(start):
        nonlocal best
        if len(chosen) > len(best):
            best = chosen[:]
        for i in range(start, len(edges)):
            if len(best) == limit:           # cannot remove more
                return
            if len(chosen) + len(edges) - i <= len(best):
                return                       # cannot beat best from here
            a, b = edges[i]
            R[a].remove(b)
            R[b].remove(a)
            if feasible():
                chosen.append(edges[i])
                extend(i + 1)
                chosen.pop()
            R[a].add(b)
            R[b].add(a)

    extend(0)
    removed = set(best) | {(b, a) for a, b in best}
    return {v: [w for w in G[v] if (v, w) not in removed] for v in G}
