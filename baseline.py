"""
DFS-timestamp maze refinement for 2D mazes.

Finds a subgraph G' of G with few edges such that
    d_G'(u, v) <= d_G(u, v) + 2   for all vertices u, v.

1. DFS from the smallest vertex. Its spanning tree stays in G', so G' is
   connected; only non-tree edges are candidates for removal.
2. In an undirected DFS every non-tree edge is a back edge. Discovery times
   orient it as (ancestor, descendant), and it closes a fundamental cycle of
   length depth[b] - depth[a] + 1. Shortest cycles are tried first.
3. Removing (a, b) changes distances from a source s only if
   |d(s, a) - d(s, b)| = 1, so only those BFS rows are recomputed.
4. Removing edges never shortens a distance, so an edge that cannot be removed
   now never can be: one pass gives a maximal (not always maximum) removal set.

Time: O(V(V + E)) for the distances, plus O(k(V + E)) per back edge, where
k <= V is the number of affected sources.
"""

from collections import deque


def refine_2d(G):
    """
    Refine a 2D maze.

    G:       connected maze as an adjacency list {(row, col): [neighbours]}
    returns: G' as an adjacency list (G is not modified)
    """
    if not G:
        return {}
    if any(len(v) != 2 for v in G):
        raise ValueError("2D vertices must be (row, col)")

    R = {v: set(G[v]) for v in G}

    def bfs(s):
        """Distances from s in the current R."""
        dist = {s: 0}
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in R[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    # Iterative DFS with discovery timestamps.
    root = min(G)
    disc, parent, depth = {root: 0}, {root: None}, {root: 0}
    stack = [(root, iter(sorted(G[root])))]
    while stack:
        u, neighbours = stack[-1]
        for v in neighbours:
            if v not in disc:                          # tree edge (u, v)
                disc[v] = len(disc)
                parent[v], depth[v] = u, depth[u] + 1
                stack.append((v, iter(sorted(G[v]))))
                break
        else:                                          # u is finished
            stack.pop()
    if len(disc) != len(G):
        raise ValueError("maze must be connected")

    # Back edges (a = ancestor, b = descendant), shortest cycle first.
    back_edges = sorted(
        (depth[b] - depth[a] + 1, a, b)
        for a in G for b in G[a]
        if disc[a] < disc[b] and parent[b] != a
    )

    dist_G = {s: bfs(s) for s in G}                    # R equals G here
    dist_R = dict(dist_G)

    for _, a, b in back_edges:
        R[a].remove(b)
        R[b].remove(a)
        new_rows, valid = {}, True
        for s in G:
            if abs(dist_R[s][a] - dist_R[s][b]) != 1:
                continue                               # row cannot change
            row = bfs(s)
            if any(row[v] > dist_G[s][v] + 2 for v in G):
                valid = False
                break
            new_rows[s] = row
        if valid:
            dist_R.update(new_rows)
        else:
            R[a].add(b)
            R[b].add(a)

    return {v: [w for w in G[v] if w in R[v]] for v in G}
