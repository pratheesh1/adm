"""
Brute force baseline algorithm for maze refinement problem.

Strategy: Iteratively remove edges and check if the constraint is still satisfied.
This greedy edge-removal approach finds a valid refined maze by trying to minimize
edges while maintaining the distance constraint.
"""

import networkx as nx
from itertools import combinations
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


def brute_force_edge_removal(maze: Maze, max_iterations=None):
    """
    Brute force algorithm: iteratively remove edges while maintaining constraint.

    This greedy approach tries to remove each edge one at a time and checks if
    the resulting graph still satisfies the distance constraint. Edges that can
    be removed are permanently removed, and the process repeats.

    Args:
        maze: Original maze (Maze object)
        max_iterations: Maximum number of removal attempts (None for unlimited)

    Returns:
        Tuple of (refined_maze, num_edges_removed, iterations_performed)
    """
    M = maze.graph
    current_edges = list(M.edges())
    current_graph = M.copy()

    iteration = 0
    edges_removed = 0

    while True:
        if max_iterations and iteration >= max_iterations:
            break

        iteration += 1
        removed_this_round = False
        edges_to_check = list(current_graph.edges())

        # Try to remove each edge
        for edge in edges_to_check:
            # Create a test graph without this edge
            test_graph = current_graph.copy()
            test_graph.remove_edge(*edge)

            # Check if it's still valid
            test_maze = Maze(test_graph)
            if maze.check(test_maze):
                # Edge can be safely removed
                current_graph = test_graph
                edges_removed += 1
                removed_this_round = True
                break  # Restart the loop after each removal

        # If no edges were removed this round, we're done
        if not removed_this_round:
            break

    refined_maze = Maze(current_graph)
    return refined_maze, edges_removed, iteration


def brute_force_exhaustive_subsets(maze: Maze, max_edges_to_remove=None):
    """
    More thorough brute force: try all possible edge subsets (exponential).

    This explores all possible subsets of edges and finds those that satisfy
    the constraint, returning the one with minimum edges.

    Args:
        maze: Original maze (Maze object)
        max_edges_to_remove: Only try subsets with at most this many removals

    Returns:
        Tuple of (refined_maze, num_edges_removed)
    """
    M = maze.graph
    edges = list(M.edges())
    num_edges = len(edges)

    # Determine how many edges to potentially remove
    max_removals = max_edges_to_remove if max_edges_to_remove else num_edges // 2

    best_refined = None
    best_edges_removed = 0

    # Try removing k edges, starting from most removals down
    for k in range(max_removals, -1, -1):
        found_valid = False

        # Try all combinations of k edges to remove
        for edges_to_remove in combinations(range(num_edges), k):
            edges_to_remove_set = set(edges_to_remove)

            # Build the graph with these edges removed
            test_graph = nx.Graph()
            test_graph.add_nodes_from(M.nodes())
            for i, edge in enumerate(edges):
                if i not in edges_to_remove_set:
                    test_graph.add_edge(*edge)

            # Check if it's valid
            test_maze = Maze(test_graph)
            if maze.check(test_maze):
                best_refined = test_maze
                best_edges_removed = k
                found_valid = True
                break  # Found a valid solution with k removals

        if found_valid:
            break  # Don't try fewer removals

    if best_refined is None:
        best_refined = Maze(M.copy())

    return best_refined, best_edges_removed


def run_baseline_demo():
    """Run brute force algorithms on example maze."""

    # Example maze from visualization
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

    maze = Maze(grid_graph(n, m, E))
    print(f"Original maze has {len(maze.graph.edges())} edges\n")

    # Run greedy edge removal
    print("=== Greedy Edge Removal (Brute Force Approach) ===")
    start = time.time()
    refined1, removed1, iterations1 = brute_force_edge_removal(maze)
    time1 = time.time() - start

    print(f"Edges removed: {removed1}")
    print(f"Final edges: {len(refined1.graph.edges())}")
    print(f"Iterations: {iterations1}")
    print(f"Time: {time1:.4f} seconds")
    print(f"Valid: {maze.check(refined1)}\n")


if __name__ == "__main__":
    run_baseline_demo()
