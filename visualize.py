import networkx as nx
import matplotlib.pyplot as plt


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

    def draw(self, ax=None, title=None):
        """Draw the maze as a grid of walls."""
        if ax is None:
            _, ax = plt.subplots(figsize=(4, 4))
        nodes = list(self.graph.nodes())
        n = max(r for r, _ in nodes)
        m = max(c for _, c in nodes)
        G = self.graph
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title)
        for r in range(1, n + 1):
            for c in range(1, m + 1):
                if c == m or not G.has_edge((r, c), (r, c + 1)):
                    ax.plot([c + .5, c + .5], [-r - .5, -r + .5], "k", lw=3)
                if r == n or not G.has_edge((r, c), (r + 1, c)):
                    ax.plot([c - .5, c + .5], [-r - .5, -r - .5], "k", lw=3)
        ax.plot([.5, m + .5], [-.5, -.5], "k", lw=3)
        ax.plot([.5, .5], [-n - .5, -.5], "k", lw=3)
        ax.scatter([c for r, c in nodes], [-r for r, _ in nodes], s=20, c="k", zorder=3)
        return ax

    def draw_graph(self, ax=None, title=None):
        """Draw the graph itself: nodes at grid positions, edges as line segments."""
        if ax is None:
            _, ax = plt.subplots(figsize=(4, 4))
        G = self.graph
        pos = {(r, c): (c, -r) for r, c in G.nodes()}
        nx.draw(G, pos=pos, ax=ax, node_size=60, node_color="k",
                edge_color="gray", width=2)
        ax.set_aspect("equal")
        if title:
            ax.set_title(title)
        return ax


def grid_graph(n, m, edges):
    """Build a graph on the n x m grid with the given edges."""
    G = nx.Graph()
    G.add_nodes_from((r, c) for r in range(1, n + 1) for c in range(1, m + 1))
    G.add_edges_from(edges)
    return G

"""
# Usage
M_edges = [
    ((1,1),(2,1)), ((1,2),(2,2)), ((1,3),(2,3)),
    ((2,1),(2,2)), ((2,2),(2,3)),
    ((2,1),(3,1)), ((2,2),(3,2)),
    ((3,1),(3,2)), ((3,2),(3,3)),
]
R_edges = [
    ((1,1),(2,1)), ((1,2),(2,2)), ((1,3),(2,3)),
    ((2,1),(2,2)), ((2,2),(2,3)),
    ((2,2),(3,2)),
    ((3,1),(3,2)), ((3,2),(3,3)),
]

maze = Maze(grid_graph(3, 3, M_edges))
refined = Maze(grid_graph(3, 3, R_edges))

print("Valid refinement:", maze.check(refined))

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
maze.draw(axes[0, 0], "M as maze")
refined.draw(axes[0, 1], "R as maze")
maze.draw_graph(axes[1, 0], "M as graph")
refined.draw_graph(axes[1, 1], "R as graph")
plt.tight_layout()
plt.show()
"""

n, m = 5, 5

V = [(r, c) for r in range(1, n + 1) for c in range(1, m + 1)]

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

maze.draw_graph()
plt.tight_layout()
plt.show()
