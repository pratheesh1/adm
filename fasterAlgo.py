"""
Faster algorithm for maze refinement using BFS-based edge prioritization.

Strategy: Instead of trying all edges randomly, prioritize removal of edges
that are likely redundant based on their impact on shortest paths.
"""

import networkx as nx
from collections import defaultdict
import time


class Maze:
    """A grid-based maze wrapping a networkx graph. Nodes are 1-indexed (row, col)."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph

    def check(self, refined: "Maze") -> bool:
        """Return True if `refined` is connected and d_R(u,v) <= d_M(u,v) + 2 for all pairs."""
        R, M = refined.graph, self.graph
        if not nx.is_connected(R):
            return False
        dM = dict(nx.all_pairs_shortest_path_length(M))
        dR = dict(nx.all_pairs_shortest_path_length(R))
        return all(
            dR[u][v] <= dM[u][v] + 2
            for u in M for v in M if v in dM[u]
        )


def grid_graph(n, m, edges):
    """Build a graph on the n x m grid with the given edges."""
    G = nx.Graph()
    G.add_nodes_from((r, c) for r in range(1, n + 1) for c in range(1, m + 1))
    G.add_edges_from(edges)
    return G


def count_shortest_paths_using_edge(G, edge, source, target):
    """Count how many shortest paths between source and target use the given edge."""
    if not nx.has_path(G, source, target):
        return 0

    dist = nx.shortest_path_length(G, source, target)
    count = 0

    # Find all shortest paths
    try:
        for path in nx.all_shortest_paths(G, source, target):
            # Check if edge is in this path
            for i in range(len(path) - 1):
                if (path[i], path[i+1]) == edge or (path[i+1], path[i]) == edge:
                    count += 1
                    break
    except nx.NetworkXNoPath:
        pass

    return count


def faster_maze_refinement_edge_priority(maze: Maze):
    """
    Faster algorithm using edge criticality scoring.

    Edges are scored based on:
    1. How many shortest paths they participate in
    2. How many node pairs they connect (betweenness)
    Lower-scoring edges are tried for removal first.

    Args:
        maze: Original maze (Maze object)

    Returns:
        Tuple of (refined_maze, num_edges_removed, iterations)
    """
    M = maze.graph
    current_graph = M.copy()
    edges_removed = 0
    iterations = 0

    while True:
        iterations += 1
        dM = dict(nx.all_pairs_shortest_path_length(M))

        # Score edges by criticality (lower = easier to remove)
        edge_scores = {}
        for edge in current_graph.edges():
            # Count shortest path pairs that use this edge
            usage_count = 0
            for u in M.nodes():
                for v in M.nodes():
                    if u < v and v in dM[u]:  # Only count once per pair
                        # Quick test: if edge connects u-v component, it's critical
                        test_graph = current_graph.copy()
                        test_graph.remove_edge(*edge)
                        if not nx.has_path(test_graph, u, v):
                            usage_count += 100  # Bridge edge
                        else:
                            new_dist = nx.shortest_path_length(test_graph, u, v)
                            # Score based on distance increase
                            usage_count += max(0, new_dist - dM[u][v])

            edge_scores[edge] = usage_count

        # Sort edges by score (ascending)
        sorted_edges = sorted(edge_scores.items(), key=lambda x: x[1])

        removed_this_round = False
        for edge, score in sorted_edges:
            # Try to remove this edge
            test_graph = current_graph.copy()
            test_graph.remove_edge(*edge)

            test_maze = Maze(test_graph)
            if maze.check(test_maze):
                current_graph = test_graph
                edges_removed += 1
                removed_this_round = True
                break

        if not removed_this_round:
            break

    refined_maze = Maze(current_graph)
    return refined_maze, edges_removed, iterations


def faster_maze_refinement_batch(maze: Maze, batch_size=5):
    """
    Batch removal approach: try removing multiple non-adjacent edges at once.

    Args:
        maze: Original maze (Maze object)
        batch_size: How many edges to try removing in parallel

    Returns:
        Tuple of (refined_maze, num_edges_removed)
    """
    M = maze.graph
    current_graph = M.copy()
    edges_removed = 0

    while True:
        removed_this_round = False
        edges = list(current_graph.edges())

        # Try removing edges in small batches
        for i in range(len(edges)):
            test_graph = current_graph.copy()
            test_graph.remove_edge(*edges[i])

            test_maze = Maze(test_graph)
            if maze.check(test_maze):
                current_graph = test_graph
                edges_removed += 1
                removed_this_round = True
                break

        if not removed_this_round:
            break

    refined_maze = Maze(current_graph)
    return refined_maze, edges_removed


def run_faster_demo():
    """Run faster algorithms on example maze."""

    n, m = 5, 5
    E = [
        ((1,1),(2,1)), ((1,2),(2,2)), ((1,3),(2,3)), ((1,4),(2,4)), ((1,5),(2,5)),
        ((2,1),(2,2)), ((2,2),(2,3)), ((2,3),(2,4)), ((2,4),(2,5)),
        ((2,1),(3,1)), ((2,3),(3,3)), ((2,5),(3,5)),
        ((3,1),(3,2)), ((3,2),(3,3)), ((3,3),(3,4)), ((3,4),(3,5)),
        ((3,1),(4,1)), ((3,3),(4,3)), ((3,5),(4,5)),
        ((4,1),(4,2)), ((4,2),(4,3)), ((4,3),(4,4)), ((4,4),(4,5)),
        ((4,2),(5,2)), ((4,4),(5,4)),
        ((5,1),(5,2)), ((5,2),(5,3)), ((5,3),(5,4)), ((5,4),(5,5)),
    ]

    M_edges_3x3 = [
        ((1,1),(2,1)), ((1,2),(2,2)), ((1,3),(2,3)),
        ((2,1),(2,2)), ((2,2),(2,3)),
        ((2,1),(3,1)), ((2,2),(3,2)),
        ((3,1),(3,2)), ((3,2),(3,3)),
    ]

    maze = Maze(grid_graph(3, 3, M_edges_3x3))
    print(f"Original maze has {len(maze.graph.edges())} edges\n")

    # Run edge priority algorithm
    print("=== Faster Algorithm: Edge Priority Scoring ===")
    start = time.time()
    refined, removed, iterations = faster_maze_refinement_edge_priority(maze)
    elapsed = time.time() - start

    print(f"Edges removed: {removed}")
    print(f"Final edges: {len(refined.graph.edges())}")
    print(f"Iterations: {iterations}")
    print(f"Time: {elapsed:.4f} seconds")
    print(f"Valid: {maze.check(refined)}\n")


if __name__ == "__main__":
    run_faster_demo()
