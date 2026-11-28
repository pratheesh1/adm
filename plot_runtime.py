"""
Plot the running times recorded by baseline.py and fasterAlgo.py.

Reads test-output/<input>_runtime_baseline.csv and
test-output/<input>_runtime_fasterAlgo.csv (written by the two programs on
<input>.txt) and saves plots/runtime.png, plus report/runtime.pdf for the
report.

Usage (needs matplotlib):
    python3 plot_runtime.py [input.txt]      # default: test-input/test.txt
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROGRAMS = ["baseline", "fasterAlgo"]

# Fixed order and colours; each series also has its own marker, so the plot
# does not rely on colour alone.
SERIES = [
    ("exact", "Exact search (baseline)", "#2a78d6", "o"),
    ("timestamp", "DFS-timestamp heuristic", "#eb6834", "s"),
    ("random", "Random-order greedy", "#8a5a00", "D"),
    ("highway", "Highway construction", "#1baf7a", "^"),
]


def load(stem):
    rows = []
    for path in (os.path.join("test-output", f"{stem}_runtime_{p}.csv") for p in PROGRAMS):
        if os.path.exists(path):
            with open(path, newline="") as f:
                rows += list(csv.DictReader(f))
    return rows


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("test-input", "test.txt")
    rows = load(os.path.splitext(os.path.basename(path))[0])
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    for key, label, color, marker in SERIES:
        points = sorted((int(r["E"]), float(r["seconds"]))
                        for r in rows if r["algorithm"] == key and float(r["seconds"]) > 0)
        if not points:
            continue
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, marker=marker, markersize=6, linewidth=2,
                markeredgecolor="white", markeredgewidth=1, label=label)
        ax.annotate(label.split(" (")[0], (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color="#333333")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of edges |E| (log scale)")
    ax.set_ylabel("Running time in seconds (log scale)")
    ax.grid(True, which="major", color="#e4e4e0", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#555555", labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(right=ax.get_xlim()[1] * 4)          # room for the end labels
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    fig.savefig(os.path.join("plots", "runtime.png"))
    if os.path.isdir("report"):
        fig.savefig(os.path.join("report", "runtime.pdf"))
    print("Saved plots/runtime.png" + (" and report/runtime.pdf" if os.path.isdir("report") else ""))


if __name__ == "__main__":
    main()
