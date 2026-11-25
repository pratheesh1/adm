"""Refine a maze and plot it before and after."""

from baseline import refine_2d
from fasterAlgo import refine_3d
from visualize import visualize

RESOLUTION = 150


def main(G, type):
    """
    Refine G, save a before/after plot to {type}_result.png in the current
    directory (overwriting an earlier one), and return G'.

    G:    adjacency list {vertex: [neighbours]}
    type: "2D" or "3D"
    """
    if type == "2D":
        refined = refine_2d(G)
    elif type == "3D":
        refined = refine_3d(G)
    else:
        raise ValueError(f"type must be '2D' or '3D', got {type!r}")

    visualize(f"{type}_result.png", RESOLUTION, type, G, refined)
    return refined


if __name__ == "__main__":
    maze_2d = {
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
    maze_3d = {  # the full 2 x 2 x 2 cube
        (1, 1, 1): [(1, 1, 2), (1, 2, 1), (2, 1, 1)],
        (1, 1, 2): [(1, 1, 1), (1, 2, 2), (2, 1, 2)],
        (1, 2, 1): [(1, 1, 1), (1, 2, 2), (2, 2, 1)],
        (1, 2, 2): [(1, 1, 2), (1, 2, 1), (2, 2, 2)],
        (2, 1, 1): [(1, 1, 1), (2, 1, 2), (2, 2, 1)],
        (2, 1, 2): [(1, 1, 2), (2, 1, 1), (2, 2, 2)],
        (2, 2, 1): [(1, 2, 1), (2, 1, 1), (2, 2, 2)],
        (2, 2, 2): [(1, 2, 2), (2, 1, 2), (2, 2, 1)],
    }
    for maze, kind in ((maze_2d, "2D"), (maze_3d, "3D")):
        refined = main(maze, kind)
        before, after = (sum(map(len, g.values())) // 2 for g in (maze, refined))
        print(f"{kind}: {before} -> {after} edges")
