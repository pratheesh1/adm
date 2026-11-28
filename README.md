# Refining a Maze with Additive Stretch Two

Code for the CMPT 360 report *Refining a Maze with Additive Stretch Two*
(`report/report.pdf`). Given a connected maze `M`, each program finds a
spanning subgraph `R` such that every distance grows by at most 2:

    d_R(u, v) <= d_M(u, v) + 2   for all vertices u, v

and removes as many edges as it can.

## Files

| File | Contents |
|---|---|
| `baseline.py` | Exact search (report, Section 1). Returns a refinement with the fewest edges. Exponential time. |
| `fasterAlgo.py` | DFS-timestamp heuristic (Section 2) and random-order greedy (the Rand column of Table 1) for any maze, and the highway construction (Section 3) for complete grids `[n]^d`. |
| `test-input/test.txt` | The test cases: every maze and grid in Section 2 and Table 1 of the report. |
| `test-input/plot_test.txt` | A small test file (at most 3D) with every maze and grid drawn in the report's figures. |
| `test-output/` | The refined graphs and timings written by the two programs. |
| `plot_tests.py` | Draws each case of an input file next to its refinement from an output file, into `plots/`. |
| `plot_runtime.py` | Plots the running times recorded by the two programs. |
| `plots/` | The drawings made from `plot_test.txt`, and the runtime plot `runtime.png`. |
| `report/` | The report (LaTeX source and PDF). |
| `archive/` | Earlier code, experiments, slides and the first report draft, kept for the development history. |

## Requirements

- Python 3.9 or later. `baseline.py` and `fasterAlgo.py` use only the
  standard library.
- `plot_tests.py` and `plot_runtime.py` also need matplotlib
  (`pip install matplotlib`).

## How to run

Both programs take the input file as a parameter (default `test-input/test.txt`):

```bash
python3 baseline.py test-input/test.txt
python3 fasterAlgo.py test-input/test.txt
python3 plot_runtime.py test-input/test.txt          # after the two programs above
```

To draw the cases in the report's figures:

```bash
python3 baseline.py test-input/plot_test.txt
python3 fasterAlgo.py test-input/plot_test.txt
python3 plot_tests.py test-input/plot_test.txt test-output/plot_test_exact_output.txt
python3 plot_tests.py test-input/plot_test.txt test-output/plot_test_timestamp_output.txt
python3 plot_tests.py test-input/plot_test.txt test-output/plot_test_random_output.txt
python3 plot_tests.py test-input/plot_test.txt test-output/plot_test_highway_output.txt
```

Running times on our machine (Apple M3 Pro, Python 3.14): `baseline.py` takes
about five minutes, almost all of it on the full 5 x 5 grid (248 s).
`fasterAlgo.py` takes about 20 minutes, almost all of it on the two heuristics
for the largest grids: on `[3]^6` the timestamp heuristic takes 137 s and the
random-order greedy, which makes three passes, 430 s. The highway construction
takes milliseconds on every grid.

## Input format

One test case per line. A case is the maze as an adjacency list
`{vertex: [neighbours]}`, written as a Python literal. Vertices are tuples of
coordinates, numbered from 1: `(row, col)` in 2D, `(x1, ..., xd)` in `d`
dimensions. A line starting with `#` gives a name to the case on the next line;
blank lines are ignored. Example (a 2 x 2 maze with one wall):

```
# 2 x 2 maze with one wall
{(1,1):[(2,1)],(1,2):[(2,2)],(2,1):[(1,1),(2,2)],(2,2):[(1,2),(2,1)]}
```

In `test-input/test.txt` each name also states the values reported in the paper, so the
output can be checked against it line by line.

## Output

Both programs have the same structure: read every case, run each algorithm,
check the result on all pairs of vertices by BFS, print one line per algorithm,
and write two kinds of file into `test-output/`, named after the input `<input>.txt`:

- `test-output/<input>_<algorithm>_output.txt`, one per algorithm (`exact`, `timestamp`,
  `random`, `highway`): the refined graphs in the input format, one per line, in the
  same order and with the same number of cases as the input. Each `#` line
  repeats the case name and adds the algorithm and the number of edges removed.
  A case the algorithm skipped is written as `None`.
- `test-output/<input>_runtime_<program>.csv`: the timings.

The output files have one file per algorithm, rather than a single
`<input>_output.txt`, because `fasterAlgo.py` runs three algorithms on each case.

A printed line looks like

```
Complete grid [4]^2 (Table 1). Report: exact removes 8, timestamp removes 6, highway removes 6
  |V| = 16, |E| = 24
  timestamp: removed     6, kept    18, feasible True, 0.000 s
    highway: removed     6, kept    18, feasible True, 0.000 s
```

`feasible True` means the independent all-pairs check confirmed
`d_R(u, v) <= d_M(u, v) + 2`.

Some algorithm/case pairs are skipped, and print `skipped`:

- `baseline.py` runs the exact search only on cases with at most 40 edges.
  These are exactly the cases whose optimum the report gives (up to the full
  5 x 5 grid); larger cases would not finish in reasonable time.
- `fasterAlgo.py` runs the timestamp heuristic and the random-order greedy on
  cases with at most 3000 edges. Only `[4]^6` (18432 edges) is skipped; the
  report has no result from either for it.
- The random-order greedy tries every edge once, in a random order, with the
  same all-pairs check, for seeds 0, 1 and 2, and keeps the best result.
- The highway construction applies only to complete grids `[n]^d`, so it is
  skipped on mazes with walls.

## Results

All results match the report.

| Case | Exact | Timestamp | Random | Highway |
|---|---:|---:|---:|---:|
| 3 x 3 maze from the problem statement | 1 | 1 | 1 | - |
| Full 2 x 3 grid | 2 | 1 | 2 | - |
| 3 x 3 maze, full grid minus two edges | 2 | 1 | 2 | - |
| `[3]^2` | 4 | 2 | 4 | 4 |
| `[4]^2` | 8 | 6 | 7 | 6 |
| `[5]^2` | 14 | 9 | 13 | 12 |
| `[3]^3` | - | 16 | 19 | 24 |
| `[6]^2` | - | 15 | 19 | 20 |
| `[3]^4` | - | 79 | 87 | 108 |
| `[5]^3` | - | 98 | 109 | 120 |
| `[3]^5` | - | 311 | 341 | 432 |
| `[20]^2` | - | 228 | 211 | 247 |
| `[8]^3` | - | 441 | 441 | 560 |
| `[5]^4` | - | 711 | 737 | 900 |
| `[3]^6` | - | 1168 | 1240 | 1620 |
| `[4]^6` | - | - | - | 7680 |

Numbers are edges removed; `-` means skipped. For `[4]^6` the report's Table 1
gives 9216, which uses two elevator axes; the one-axis construction implemented
here removes 7680, as the table's footnote states.

`python3 plot_runtime.py` turns the two CSV files into `plots/runtime.png` (and
`report/runtime.pdf`, Figure 4 of the report): running time against the number
of edges, on log scales, for the four algorithms.

## Drawings

`plot_tests.py <input.txt> <output.txt>` reads two files with the same number
of cases and draws each case next to its refinement, as
`plots/<input>_<algorithm>_<NN>.png`. Removed edges are dashed red, and the
title says whether the all-pairs check passed.

- 2D: the top row shows the maze as walls and cells, the bottom row as a
  graph; input on the left, output on the right.
- 3D: a 3D view of each, and below it one panel per layer. The layer is the
  first coordinate, the elevator axis of the highway construction.
- Cases in more than three dimensions, and skipped cases, are listed but not
  drawn.

`test-input/plot_test.txt` contains every maze and grid that appears in a figure of the
report: the 2 x 2, 2 x 3 and 2 x 5 grids, the two 3 x 3 mazes, the full grids
from 3 x 3 to 8 x 8, and `[3]^3`. The drawings reproduce the report's figures:
the exact optimum of the 2 x 3 grid (Figure 1) and of the 4 x 4 grid
(Figure 18), the timestamp result on the 3 x 3 maze and the 2 x 3 grid
(Figure 2), and the highways on the 3 x 3, 4 x 4, 5 x 5, 6 x 6, 7 x 7 and 8 x 8
grids and on `[3]^3` (Figures 3, 8, 9, 16, 17 and 18). Figures 6, 7 and 15 show
deliberately bad deletions to explain the proof; their grids are in the file,
but no algorithm produces those deletions.

## Development history

The full development history is at <https://github.com/pratheesh1/adm>.
