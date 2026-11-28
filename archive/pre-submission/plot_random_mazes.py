"""Plot random_maze_results.csv: share removed, and running time, against size."""

import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIM_COLOR = {2: "#2a78d6", 3: "#eb6834", 4: "#1baf7a", 5: "#eda100", 6: "#e87ba4"}
MARK = {2: "o", 3: "s", 4: "^", 5: "D", 6: "v"}

rows = list(csv.DictReader(open("random_maze_results.csv")))
groups = defaultdict(list)
for r in rows:
    groups[int(r["n"]), int(r["d"])].append(r)


def avg(key, rs):
    return mean(float(r[key]) / float(r["E"]) for r in rs)


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)


# Figure 1: share removed against d, one panel per n
sides = [3, 4, 5]
fig, axes = plt.subplots(1, len(sides), figsize=(13, 4.4), sharey=True)
for ax, n in zip(axes, sides):
    ds = sorted(d for m, d in groups if m == n)
    g = [groups[n, d] for d in ds]
    ax.plot(ds, [avg("tree", x) for x in g], color=MUTED, ls="--", lw=1.5,
            label="Upper bound (spanning tree)")
    ax.plot(ds, [avg("random", x) for x in g], color="#1baf7a", marker="^", lw=2, ms=7,
            mec="white", label="Random-order greedy")
    ax.plot(ds, [avg("dfs", x) for x in g], color="#eb6834", marker="s", lw=2, ms=7,
            mec="white", label="DFS greedy")
    ax.set_title(f"n = {n}", color=INK)
    ax.set_xlabel("dimension d", color=MUTED)
    ax.set_xticks(ds)
    ax.set_ylim(0, 0.6)
    style(ax)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("fraction of maze edges removed", color=MUTED)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
fig.suptitle("Random mazes in [n]^d: share of edges removable (mean of 3 mazes)", color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("random_maze_share.png", dpi=150)

# Figure 2: running time against number of edges, log-log
fig, ax = plt.subplots(figsize=(8, 5.2))
for d, color in DIM_COLOR.items():
    pts = sorted((mean(float(r["E"]) for r in rs), mean(float(r["dfs_seconds"]) for r in rs))
                 for (n, dd), rs in groups.items() if dd == d)
    pts = [p for p in pts if p[1] > 0]            # sub-millisecond runs round to 0
    if pts:
        ax.plot(*zip(*pts), color=color, marker=MARK[d], lw=2, ms=7, mec="white",
                label=f"d = {d}")
pts = [(float(r["E"]), float(r["dfs_seconds"])) for r in rows if float(r["dfs_seconds"]) > 0.05]
slope, icept = np.polyfit(np.log(np.array(pts)[:, 0]), np.log(np.array(pts)[:, 1]), 1)
xs = np.array([min(p[0] for p in pts), max(p[0] for p in pts)])
ax.plot(xs, np.exp(icept) * xs ** slope, color=MUTED, ls="--", lw=1.2,
        label=f"fit: time ∝ E^{slope:.2f}")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("edges in the maze, E", color=MUTED)
ax.set_ylabel("seconds (DFS greedy, numpy version)", color=MUTED)
ax.set_title("Running time on random mazes (mean of 3 mazes)", color=INK)
style(ax)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("random_maze_time.png", dpi=150)
print(f"time exponent {slope:.2f}")
