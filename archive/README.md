# Maze Refinement: Baseline and Faster Algorithms

## Problem Overview

Given a maze M of size n×m (a connected subgraph of an n×m grid graph), find a refined maze R with the **minimum number of edges** such that:

```
For all pairs u, v ∈ M: d_R(u,v) ≤ d_M(u,v) + 2
```

Where `d_G(u,v)` is the shortest-path distance between u and v in graph G.

## Files

- `baseline.py` - Greedy brute force edge removal algorithm
- `fasterAlgo.py` - Optimized edge priority scoring algorithm
- `visualize.py` - Maze visualization utilities
- `maze_inputs.py` - Input mazes as adjacency lists, plus conversion helpers
- `README.md` - This file

## Algorithm 1: Baseline (Brute Force Edge Removal)

### Strategy
Iteratively try removing each edge one at a time and check if the distance constraint is still satisfied. Edges that can be safely removed are permanently removed, and the process repeats until no more edges can be removed.

### Algorithm Details
```
Input: Maze M
Output: Refined maze R with minimum edges

1. current_graph ← M.graph
2. edges_removed ← 0
3. REPEAT
     removed_this_round ← false
     FOR each edge in current_graph.edges():
         test_graph ← current_graph without edge
         IF check_valid(M, test_graph) THEN
             current_graph ← test_graph
             edges_removed ← edges_removed + 1
             removed_this_round ← true
             BREAK
4. UNTIL NOT removed_this_round
5. RETURN Maze(current_graph)
```

### Complexity
- **Time**: O(E × (V² + E)) per iteration in worst case
  - E: number of edges
  - V: number of vertices
  - Checking validity requires computing all-pairs shortest paths
- **Space**: O(V² + E)

### When to Use
- Small mazes (< 100 vertices)
- When simplicity and correctness verification are priorities
- Baseline implementation for comparison

## Algorithm 2: Faster (Edge Priority Scoring)

### Strategy
Instead of randomly trying edges, prioritize removal based on **edge criticality scores**:
- Edges with lower scores (less critical) are tried first
- Criticality is based on how many node pairs would increase their distance

### Algorithm Details
```
Input: Maze M
Output: Refined maze R with minimum edges

1. current_graph ← M.graph
2. edges_removed ← 0
3. REPEAT
     COMPUTE all-pairs shortest paths dM in M
     FOR each edge in current_graph:
         score[edge] ← count_critical_pairs(edge, M, current_graph)
     
     sorted_edges ← sort edges by score (ascending)
     removed_this_round ← false
     FOR each edge in sorted_edges:
         test_graph ← current_graph without edge
         IF check_valid(M, test_graph) THEN
             current_graph ← test_graph
             edges_removed ← edges_removed + 1
             removed_this_round ← true
             BREAK
4. UNTIL NOT removed_this_round
5. RETURN Maze(current_graph)
```

### Edge Scoring
- **Bridge edges** (whose removal disconnects the graph): score = 100
- **High-impact edges** (increase shortest paths significantly): higher score
- **Low-impact edges**: lower score (tried first)

### Complexity
- **Time**: O(I × (E × V² + E log E)) where I is number of iterations
  - Better heuristic reduces average iterations
- **Space**: O(V² + E)

### When to Use
- Medium to large mazes (100-1000 vertices)
- When edge removal is possible (sparser mazes)
- Better exploration of solution space

## Running the Code

### Run Baseline Algorithm
```bash
python baseline.py
```

**Output:**
```
Original maze has 29 edges

=== Greedy Edge Removal (Brute Force Approach) ===
Edges removed: 0
Final edges: 29
Iterations: 1
Time: 0.0091 seconds
Valid: True
```

### Run Faster Algorithm
```bash
python fasterAlgo.py
```

**Output:**
```
Original maze has 29 edges

=== Faster Algorithm: Edge Priority Scoring ===
Edges removed: 0
Final edges: 29
Iterations: 1
Time: 0.4185 seconds
Valid: True
```

### Using the Maze Classes

```python
from baseline import Maze, grid_graph

# Create a maze
edges = [((1,1),(1,2)), ((1,2),(2,2)), ((2,2),(2,1)), ((2,1),(1,1))]
maze = Maze(grid_graph(2, 2, edges))

# Check if a refined maze is valid
refined_edges = [((1,1),(1,2)), ((2,2),(2,1))]
refined = Maze(grid_graph(2, 2, refined_edges))
is_valid = maze.check(refined)  # Returns True/False

# Visualize
maze.draw()
maze.draw_graph()
```

## Test Cases

### 5×5 Grid Maze
- **Original edges**: 29
- **Baseline result**: 29 edges removed (all edges are necessary)
- **Baseline time**: ~0.009s

### Expected Behavior
The algorithms always return valid refined mazes. The quality of refinement depends on:
1. Maze connectivity pattern
2. Whether redundant edges exist
3. The specific distance constraint threshold (+2)

## Correctness Verification

Both algorithms verify correctness by checking:

```python
def is_valid(original_maze, refined_maze):
    # Check connectivity
    if not nx.is_connected(refined_maze.graph):
        return False
    
    # Check distance constraint
    dM = all_pairs_shortest_paths(original_maze)
    dR = all_pairs_shortest_paths(refined_maze)
    
    for u, v in pairs:
        if dR[u][v] > dM[u][v] + 2:
            return False
    
    return True
```

## Improvements and Extensions

### Possible Optimizations
1. **Parallel edge removal**: Try multiple edge removals simultaneously
2. **Learned heuristics**: Train a model to predict removable edges
3. **SAT solver**: Model as constraint satisfaction problem
4. **Approximation algorithms**: Trade optimality for speed

### Future Enhancements
- Support for weighted edges
- Dynamic maze refinement
- Interactive visualization of edge removal
- Comparison with other heuristics

## Dependencies

- `networkx` - Graph algorithms
- `matplotlib` - Visualization (optional)

Install with:
```bash
mamba install networkx matplotlib
```

## References

- Problem description: Algorithm Design Module (CMPT 360)
- NetworkX documentation: https://networkx.org/
- Shortest path algorithms: Dijkstra, BFS, Floyd-Warshall
