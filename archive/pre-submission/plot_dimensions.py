"""Plot dimension_results.csv: fraction of edges removed against dimension."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [("pattern", "Construction", "#2a78d6", "o"),
          ("dfs", "DFS greedy", "#eb6834", "s"),
          ("random_max", "Random-order greedy (best of 3)", "#1baf7a", "^")]

with open("dimension_results.csv") as f:
    rows = [{k: v if k == "valid" else float(v) if v else float("nan") for k, v in r.items()}
            for r in csv.DictReader(f)]

sides = [3, 4, 5, 6]
fig, axes = plt.subplots(1, len(sides), figsize=(15, 4.6), sharey=True)
for ax, n in zip(axes, sides):
    data = sorted((r for r in rows if r["n"] == n), key=lambda r: r["d"])
    ds = [r["d"] for r in data]
    ax.plot(ds, [r["tree"] / r["E"] for r in data], color=MUTED, lw=1.5, ls="--",
            label="Upper bound (spanning tree)")
    for key, label, color, marker in SERIES:
        ax.plot(ds, [r[key] / r["E"] for r in data], color=color, lw=2, marker=marker,
                ms=7, mec="white", mew=1, label=label)
    ax.set_title(f"n = {n}", color=INK, fontsize=12)
    ax.set_xlabel("dimension d", color=MUTED)
    ax.set_xticks([int(d) for d in ds])
    ax.set_xlim(1.7, max(ds) + 0.3)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel("fraction of edges removed", color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Removable share of edges in the full grid [n]^d under d_R ≤ d_G + 2",
             color=INK, fontsize=13)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("dimension_results.png", dpi=150)
