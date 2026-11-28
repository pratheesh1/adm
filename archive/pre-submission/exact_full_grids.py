"""
Exact optimum on the full n x n grid, for comparison with the highway
construction and the upper bounds in the report.

    python3 exact_full_grids.py        # n = 3, 4   (under a second)
    python3 exact_full_grids.py 5      # n = 3 .. 5 (about 7 minutes for n = 5)
"""

import sys
import time

from exact import refine_exact


def full_grid(n):
    """Adjacency list of the full n x n grid, vertices (row, col), 1-indexed."""
    G = {(r, c): [] for r in range(1, n + 1) for c in range(1, n + 1)}
    for r, c in G:
        for w in ((r, c + 1), (r + 1, c)):
            if w in G:
                G[(r, c)].append(w)
                G[w].append((r, c))
    return G


if __name__ == "__main__":
    largest = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for n in range(3, largest + 1):
        G = full_grid(n)
        start = time.time()
        R = refine_exact(G)
        seconds = time.time() - start
        E = sum(map(len, G.values())) // 2
        removed = sorted((u, v) for u in G for v in G[u] if u < v and v not in R[u])
        highway = (n - 1) * (2 * n // 3)
        print(f"n={n}: |E|={E}, optimum removes {len(removed)}, "
              f"highways remove {highway}, {seconds:.1f}s")
        print("  removed:", removed)
