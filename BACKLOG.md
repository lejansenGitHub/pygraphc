# Backlog

Operations a caller needed and pygraphc did not offer. An entry is a finding, not a promise: whether to extend the
library is decided per entry.

Each entry says what is missing, what it is needed for, and what the caller does until then. An entry is added when a
caller runs into the gap, checked against the code of that day, and removed by the pull request that closes it.

## Needed today (a caller works around it)

### Spanning forest with edge indices and signed fundamental loops

- **Missing:** a spanning forest as edge indices, and the loop each remaining edge closes as edge indices with a sign
  for the direction the edge is passed in. `cycle_basis` lists nodes, which does not tell parallel edges apart.
- **Needed for:** a cycle matrix of a multigraph.
- **Until then:** the caller builds a breadth-first forest in Python.
- **Checked:** 2026-12-28, c35f4db.

### `two_edge_connected_components` on a `GraphView`

- **Missing:** the method exists on `Graph` and as a function, not on a view with masks.
- **Needed for:** several analyses on masked variants of one graph without building it again; at 225,000 edges the
  build cost far more than the algorithm.
- **Until then:** the caller builds a second graph.
- **Checked:** 2026-12-28, c35f4db.

### Traversal order with parents

- **Missing:** a breadth-first traversal from a chosen root that also returns the parent of every node, or the edge
  index it was reached by. `bfs` returns the order only.
- **Needed for:** passing values up or down a tree, for example the tree that `critical_edges`, `component_labels` and
  `quotient_edges` give for the parts of a graph joined by single edges.
- **Until then:** the caller walks the tree in Python.
- **Checked:** 2026-12-28, c35f4db.

### Self-loops in the provenance of a reduction

- **Missing:** `reduce` lets a self-loop leave with its node, as documented, but the loop then appears nowhere in the
  result: not in `provenance`, not in `dropped`, not in the folded nodes. A caller that expands the reduced graph again
  loses the edge without a sign.
- **Example:** `reduce(MultiGraph([0, 1, 2], {"e": (0, 1), "f": (1, 2), "loop": (1, 1)}), {0, 2})` returns
  `Series(e, f)` between 0 and 2 and no trace of `"loop"`; the same for a loop on a pendant node. All three engines
  agree. With the pendant action `keep` the loop survives on a pendant node, not on a series node.
- **Needed for:** expanding a reduced graph back to every edge of the input.
- **Until then:** the caller preserves every node that has a self-loop.
- **Checked:** 2026-12-28, c35f4db.

### All series chains of a provenance tree in linear time

- **Missing:** `series_chain` walks the whole subtree on every call to find the nodes each piece spans. Calling it
  level by level down a nested tree is therefore quadratic in the depth, though every tree node lies on one chain only.
- **Example:** edges `(0, 1)` and for each `i` from 0 to `n - 1` `(i + 1, i + 2)` and `(i + 2, 0)`, reduced with
  `{0, 1}` preserved, then `series_chain` on the series child of every nested `Parallel`: 73, 299, 1241 and 5144 ms for
  `n` = 250, 500, 1000 and 2000. The reduction itself is linear with the engines `c` and `moves`.
- **Needed for:** expanding a reduced graph back to its edges, in order.
- **Until then:** the caller computes the spanned nodes once and walks the chains itself.
- **Possible shape:** the chains of a whole tree in one call, or the spanned nodes as an argument to reuse.
- **Checked:** 2026-12-28, c35f4db.

### 2-core with the order in which the rest was peeled

- **Missing:** removing nodes with one edge until none is left, naming for each removed edge the node it hung on, and
  leaving the cycles. `reduce` needs one preserved node per component up front and removes components without one, so a
  caller has to find a node on a cycle first.
- **Example:** edges `(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (3, 5)`: the core is the triangle; peeled are `(3, 4)` at
  3, `(3, 5)` at 3, then `(2, 3)` at 2. A self-loop counts as a cycle and stays.
- **Needed for:** handling the tree parts of a graph apart from its cycles and putting them back in reverse order.
- **Until then:** a queue over degree counts in Python, about 20 lines, linear.
- **Checked:** 2026-12-28, b5fd1de.

### Node potentials of `min_cost_flow`

- **Missing:** the dual of the flow, a potential per node with reduced costs non-negative on every residual edge.
  `min_cost_flow` returns `edge_flows` and `total_cost` only, though cost scaling keeps such prices internally.
- **Needed for:** positions on a line under difference constraints x_r >= x_l + d, the marked differences as short
  as possible in total (the flow is the dual of that programme). Among the optimal positions the caller wants the
  smallest and the largest: longest paths from either end, with every edge carrying flow held as an equality. With
  the potentials, which are an optimal solution, every reduced length is of one sign, so one Dijkstra per end gives
  them in O(m log n).
- **Until then:** the caller sweeps the positions in topological order and moves each group joined by equalities up
  to its farthest member, until nothing moves: in effect Bellman-Ford. One sweep more per time a longest path turns
  back through such a group; on a ladder-like input the count grows with its size (3 sweeps at 5,500 nodes before a
  change of the distances, 13 after it, 21 at 11,000 nodes).
- **Checked:** 2026-12-31, 82ee612.

### Edges with more than two terminals in the type of `Graph(...)`

- **Missing:** the constructor's overloads (`src/pygraphc/__init__.py`, `Graph.__init__`) type `edges_or_src` as
  `Sequence[tuple[NodeIdT, NodeIdT]] | Sequence[NodeIdT]`. A type checker therefore refuses an edge with three
  terminals, though `_parse_graph` takes edges with any number of terminals and the graph keeps them as one edge.
  `tuple[NodeIdT, ...]` would type what the graph accepts.
- **Needed for:** grid-solver's supply check, where a three-winding transformer is one edge with three terminals.
- **Until then:** grid-solver's `supply_problems` (`backend/service/grid/src/grid_parsing.py`) casts its edges to
  `list[tuple[int, int]]`, marked as a workaround. The cast goes once the type is widened.
- **Checked:** 2026-12-31, 316015f.

## Needed for planned work

These come from drawing graphs orthogonally with few crossings and bends, in linear or near-linear time.

### Planar subgraph in one pass

- **Missing:** for a graph that is not planar, a planar subgraph found in one linear pass, naming the edges left out;
  optionally followed by a pass that makes it maximal.
- **Needed for:** choosing the few edges that are added back with crossings. Without it, a caller removes one edge of a
  Kuratowski subgraph per planarity test, which is quadratic: 1,594 tests and 12 s at 5,000 edges in a prototype.
- **Known methods:** the Boyer-Myrvold edge addition can skip edges it cannot embed (planar, not always maximal);
  Djidjev and Hsu describe linear algorithms for a maximal one, without a known implementation.
- **Until then:** the loop above; the graphs in question are rare.
- **Checked:** 2026-12-28, c35f4db.

### Faces and dual graph of an embedding

- **Missing:** the faces of a rotation system as closed walks of edge ends, and the dual graph with the edge indices
  kept.
- **Needed for:** the flow network that minimises bends, and crossings as path lengths in the dual.
- **Until then:** Python code in the prototype.
- **Checked:** 2026-12-28, c35f4db.

## Defects found on the way

### Big-endian integer buffers are read in native byte order

- **Wrong:** `is_int64_format` and `is_int32_format` (`_core_src/conversion/parse.h`) skip the byte order mark of a buffer
  format, so edges in a `>i8` or `>i4` array are read with their bytes reversed. Mostly the result is an unknown node id
  and a misleading `ValueError`; if the reversed number is a node id, the edge silently goes to the wrong node.
- **Example:** `edges = np.array([[0, 1]], dtype=">i8")`, then
  `list(Graph([0, 1, 2**56], edges).connected_components())` returns `[{0, 2**56}, {1}]` instead of `[{0, 1}, {2**56}]`.
- **Possible fix:** accept native formats only and let any other buffer take the item-by-item conversion, as
  `parse_int64_list` does.
- **Until then:** the caller converts with `edges.astype("int64")`.
- **Checked:** 2026-12-29, d46cbf1.

## Under evaluation

Not known to be needed yet.

- **Triconnected components (SPQR tree):** the series-parallel reduction leaves parts joined at a pair of nodes in one
  piece; the tree would split them. Open whether real graphs have enough such parts.
- **Community detection or modular decomposition:** grouping the nodes of a directed graph into modules.
