"""
Input mazes as adjacency lists: {vertex: [neighbours]}, vertex = (row, col).

Every edge is listed from both endpoints. Neighbour order fixes the order in
which the algorithms visit edges, so it affects which of several equally good
refinements they return.
"""

import networkx as nx


def edges_to_adjacency(nodes, edges):
    """Convert an edge list to an adjacency list (isolated vertices are kept)."""
    adj = {v: [] for v in nodes}
    for u, v in edges:
        if u not in adj or v not in adj:
            raise ValueError(f"edge ({u}, {v}) uses an unknown vertex")
        if u == v:
            raise ValueError(f"self-loop at {u}")
        if v not in adj[u]:
            adj[u].append(v)
            adj[v].append(u)
    return adj


def graph_to_adjacency(G):
    """Convert a networkx graph (e.g. maze.graph) to an adjacency list."""
    return {v: list(G[v]) for v in G}


def adjacency_to_graph(adj):
    """Build a networkx graph, rejecting unknown, repeated or one-sided neighbours."""
    for u, neighbours in adj.items():
        if len(set(neighbours)) != len(neighbours):
            raise ValueError(f"repeated neighbour at {u}")
        for v in neighbours:
            if v == u:
                raise ValueError(f"self-loop at {u}")
            if v not in adj:
                raise ValueError(f"{u} lists unknown vertex {v}")
            if u not in adj[v]:
                raise ValueError(f"{u} lists {v}, but {v} does not list {u}")
    G = nx.Graph()
    G.add_nodes_from(adj)
    G.add_edges_from((u, v) for u in adj for v in adj[u])
    return G


MAZE_3X3 = {
    (1, 1): [(2, 1)],
    (1, 2): [(2, 2)],
    (1, 3): [(2, 3)],
    (2, 1): [(1, 1), (2, 2), (3, 1)],
    (2, 2): [(1, 2), (2, 1), (2, 3), (3, 2)],
    (2, 3): [(1, 3), (2, 2)],
    (3, 1): [(2, 1), (3, 2)],
    (3, 2): [(2, 2), (3, 1), (3, 3)],
    (3, 3): [(3, 2)],
}

MAZE_5X5 = {
    (1, 1): [(2, 1)],
    (1, 2): [(2, 2)],
    (1, 3): [(2, 3)],
    (1, 4): [(2, 4)],
    (1, 5): [(2, 5)],
    (2, 1): [(1, 1), (2, 2), (3, 1)],
    (2, 2): [(1, 2), (2, 1), (2, 3)],
    (2, 3): [(1, 3), (2, 2), (2, 4), (3, 3)],
    (2, 4): [(1, 4), (2, 3), (2, 5)],
    (2, 5): [(1, 5), (2, 4), (3, 5)],
    (3, 1): [(2, 1), (3, 2), (4, 1)],
    (3, 2): [(3, 1), (3, 3)],
    (3, 3): [(2, 3), (3, 2), (3, 4), (4, 3)],
    (3, 4): [(3, 3), (3, 5)],
    (3, 5): [(2, 5), (3, 4), (4, 5)],
    (4, 1): [(3, 1), (4, 2)],
    (4, 2): [(4, 1), (4, 3), (5, 2)],
    (4, 3): [(3, 3), (4, 2), (4, 4)],
    (4, 4): [(4, 3), (4, 5), (5, 4)],
    (4, 5): [(3, 5), (4, 4)],
    (5, 1): [(5, 2)],
    (5, 2): [(4, 2), (5, 1), (5, 3)],
    (5, 3): [(5, 2), (5, 4)],
    (5, 4): [(4, 4), (5, 3), (5, 5)],
    (5, 5): [(5, 4)],
}
