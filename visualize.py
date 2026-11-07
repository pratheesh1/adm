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
            _, ax = plt.subplots(figsize=(10, 10), dpi=100)
        nodes = list(self.graph.nodes())
        n = max(r for r, _ in nodes)
        m = max(c for _, c in nodes)
        G = self.graph
        ax.set_aspect("equal")
        ax.set_facecolor("#fafafa")
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=18, fontweight="bold", pad=20)

        wall_color = "#1a1a1a"
        wall_width = 4

        for r in range(1, n + 1):
            for c in range(1, m + 1):
                if c == m or not G.has_edge((r, c), (r, c + 1)):
                    ax.plot([c + .5, c + .5], [-r - .5, -r + .5], color=wall_color, lw=wall_width, solid_capstyle="round")
                if r == n or not G.has_edge((r, c), (r + 1, c)):
                    ax.plot([c - .5, c + .5], [-r - .5, -r - .5], color=wall_color, lw=wall_width, solid_capstyle="round")

        ax.plot([.5, m + .5], [-.5, -.5], color=wall_color, lw=wall_width, solid_capstyle="round")
        ax.plot([.5, .5], [-n - .5, -.5], color=wall_color, lw=wall_width, solid_capstyle="round")
        ax.scatter([c for r, c in nodes], [-r for r, _ in nodes], s=60, c="#2563eb", zorder=3, edgecolors="white", linewidth=2)

        ax.set_xlim(0, m + 1)
        ax.set_ylim(-n - 1, 0)
        return ax

    def draw_graph(self, ax=None, title=None):
        """Draw the graph itself: nodes at grid positions, edges as line segments."""
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 10), dpi=100)
        G = self.graph
        pos = {(r, c): (c, -r) for r, c in G.nodes()}
        ax.set_facecolor("#fafafa")
        nx.draw_networkx_edges(G, pos=pos, ax=ax, edge_color="#94a3b8", width=2.5, alpha=0.8)
        nx.draw_networkx_nodes(G, pos=pos, ax=ax, node_size=120, node_color="#2563eb", edgecolors="white", linewidths=2)
        ax.set_aspect("equal")
        if title:
            ax.set_title(title, fontsize=18, fontweight="bold", pad=20)
        ax.axis("off")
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

fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=100)
fig.patch.set_facecolor("#ffffff")

maze.draw(axes[0], "Maze Structure")
maze.draw_graph(axes[1], "Graph Representation")

plt.tight_layout()
plt.savefig("/Users/pratheesh/Downloads/adm_cmpt360/maze_visualization.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show()
