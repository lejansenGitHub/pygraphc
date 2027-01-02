"""Fast graph algorithms via C extensions: union-find, Tarjan's, BFS, Dijkstra."""

from __future__ import annotations

import types
from collections import deque
from collections.abc import Collection, Generator, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Generic, NewType, TypeVar, cast, overload

from pygraphc._core import all_edge_paths_ctx as _all_edge_paths_ctx
from pygraphc._core import articulation_points_by_node_id as _articulation_points_by_node_id
from pygraphc._core import articulation_points_ctx as _articulation_points_ctx
from pygraphc._core import bfs_by_node_id as _bfs_by_node_id
from pygraphc._core import bfs_ctx as _bfs_ctx
from pygraphc._core import biconnected_component_edge_labels_ctx as _biconnected_component_edge_labels_ctx
from pygraphc._core import biconnected_components_by_node_id as _biconnected_components_by_node_id
from pygraphc._core import biconnected_components_ctx as _biconnected_components_ctx
from pygraphc._core import bridges_by_node_id as _bridges_by_node_id
from pygraphc._core import bridges_ctx as _bridges_ctx
from pygraphc._core import component_labels_ctx as _component_labels_ctx
from pygraphc._core import connected_components_by_node_id as _connected_components_by_node_id
from pygraphc._core import connected_components_by_node_id_split as _connected_components_by_node_id_split
from pygraphc._core import connected_components_ctx as _connected_components_ctx
from pygraphc._core import connected_components_with_branches_ctx as _connected_components_with_branches_ctx
from pygraphc._core import connected_components_with_branches_remapped as _connected_components_with_branches_remapped
from pygraphc._core import critical_edges_ctx as _critical_edges_ctx
from pygraphc._core import cycle_basis_ctx as _cycle_basis_ctx
from pygraphc._core import dag_longest_path_ctx as _dag_longest_path_ctx
from pygraphc._core import degree_ctx as _degree_ctx
from pygraphc._core import degrees_ctx as _degrees_ctx
from pygraphc._core import dijkstra_by_node_id as _dijkstra_by_node_id
from pygraphc._core import dijkstra_ctx as _dijkstra_ctx
from pygraphc._core import edge_indices_ctx as _edge_indices_ctx
from pygraphc._core import graph_edge_count as _graph_edge_count
from pygraphc._core import graph_node_count as _graph_node_count
from pygraphc._core import graph_shape as _graph_shape
from pygraphc._core import has_multi_terminal_edges as _has_multi_terminal_edges
from pygraphc._core import in_degree_ctx as _in_degree_ctx
from pygraphc._core import incident_edges_ctx as _incident_edges_ctx
from pygraphc._core import incoming_edges_ctx as _incoming_edges_ctx
from pygraphc._core import min_cost_flow_ctx as _min_cost_flow_ctx
from pygraphc._core import multi_source_dijkstra_by_node_id as _multi_source_dijkstra_by_node_id
from pygraphc._core import multi_source_dijkstra_ctx as _multi_source_dijkstra_ctx
from pygraphc._core import neighbors_ctx as _neighbors_ctx
from pygraphc._core import out_terminal_offsets as _out_terminal_offsets
from pygraphc._core import parse_graph as _parse_graph
from pygraphc._core import planar_embedding_ctx as _planar_embedding_ctx
from pygraphc._core import predecessors_ctx as _predecessors_ctx
from pygraphc._core import quotient_edges_ctx as _quotient_edges_ctx
from pygraphc._core import series_parallel_reduce_ctx as _series_parallel_reduce_ctx
from pygraphc._core import shortest_path_lengths_by_node_id as _shortest_path_lengths_by_node_id
from pygraphc._core import shortest_path_lengths_ctx as _shortest_path_lengths_ctx
from pygraphc._core import simple_path_blocks_ctx as _simple_path_blocks_ctx
from pygraphc._core import sp_apply_batch as _sp_apply_batch
from pygraphc._core import sp_apply_move as _sp_apply_move
from pygraphc._core import sp_apply_parallel as _sp_apply_parallel
from pygraphc._core import sp_batch_moves as _sp_batch_moves
from pygraphc._core import sp_next_move as _sp_next_move
from pygraphc._core import sp_pair_edges as _sp_pair_edges
from pygraphc._core import sp_state_free as _sp_state_free
from pygraphc._core import sp_state_log as _sp_state_log
from pygraphc._core import sp_state_new as _sp_state_new
from pygraphc._core import strongly_connected_components_ctx as _strongly_connected_components_ctx
from pygraphc._core import terminal_nodes as _terminal_nodes
from pygraphc._core import terminal_offsets as _terminal_offsets
from pygraphc._core import topological_sort_by_node_id as _topological_sort_by_node_id
from pygraphc._core import topological_sort_ctx as _topological_sort_ctx
from pygraphc._dag_learn import estimate_cpds as _estimate_cpds
from pygraphc._dag_learn import hill_climb_k2 as _hill_climb_k2
from pygraphc._dag_learn import k2_local_score as _k2_local_score
from pygraphc.reduction import (
    Leaf,
    MultiGraph,
    Parallel,
    Partition,
    PendantAction,
    PendantPolicy,
    Reduced,
    Series,
    SeriesStep,
    SPTree,
    TreeRecord,
    VirtualEdgeId,
    closed,
    leaves,
    lift,
    minimal_toggles,
    paths,
    quotient,
    reduce,
    scenario,
    series_chain,
    tree_from_records,
    tree_records,
)

if TYPE_CHECKING:
    from pygraphc._core import GraphCapsule, ReductionStateCapsule

__all__ = [
    "BranchId",
    "BranchIdT",
    "EdgeIndex",
    "Graph",
    "GraphView",
    "Leaf",
    "MinCostFlow",
    "MultiGraph",
    "NodeId",
    "NodeIdT",
    "NodeMask",
    "Parallel",
    "Partition",
    "PendantAction",
    "PendantPolicy",
    "PlanarEmbedding",
    "Reduced",
    "ReductionLog",
    "ReductionState",
    "SPTree",
    "Series",
    "SeriesStep",
    "TreeRecord",
    "VirtualEdgeId",
    "articulation_points",
    "bfs",
    "biconnected_components",
    "bridges",
    "closed",
    "connected_components",
    "connected_components_with_branch_ids",
    "cycle_basis",
    "dag_longest_path",
    "eccentricity",
    "estimate_cpds",
    "for_each_edge_excluded",
    "hill_climb_k2",
    "k2_local_score",
    "leaves",
    "lift",
    "min_cost_flow",
    "minimal_toggles",
    "multi_source_shortest_path_lengths",
    "nodes_on_simple_paths",
    "paths",
    "planar_embedding",
    "quotient",
    "reduce",
    "scenario",
    "series_chain",
    "shortest_path",
    "shortest_path_lengths",
    "strongly_connected_components",
    "topological_sort",
    "tree_from_records",
    "tree_records",
    "two_edge_connected_components",
    "weakly_connected_components",
]

NodeIdT = TypeVar("NodeIdT", bound=int)
"""Node id type of a graph: any ``int`` or ``int``-based ``NewType`` the caller passes in."""

BranchIdT = TypeVar("BranchIdT", bound=int)
"""Branch id type of a graph, inferred from ``branch_ids``; ``int`` when none are given."""

BlockMemberT = TypeVar("BlockMemberT", bound=Hashable)
"""A member of a block in the block-cut tree: a node id, or a multi-terminal edge marker."""

EdgeIndex = NewType("EdgeIndex", int)
"""Position of an edge in the sequence passed to ``Graph()``. Not a branch id."""

NodeId = int
"""Backwards-compatible alias; new code should parameterize ``Graph`` instead."""

BranchId = int
"""Backwards-compatible alias; new code should parameterize ``Graph`` instead."""

NodeMask = bytes | bytearray | memoryview
"""One byte per node index; a non-zero byte marks membership. Read as a buffer, never iterated."""


# ── Connected Components (legacy index-based API kept for branch_ids) ──


def connected_components(
    node_ids: Sequence[NodeIdT],
    edges_or_src: Sequence[tuple[NodeIdT, NodeIdT]] | Sequence[NodeIdT],
    dst: Sequence[NodeIdT] | None = None,
) -> Generator[set[NodeIdT], None, None]:
    """
    Yield each connected component as a set of original node IDs.

    Two calling conventions:
        connected_components(node_ids, edges)       — edges as pairs of node IDs
        connected_components(node_ids, src, dst)     — two flat lists of node IDs
    """
    if dst is not None:
        sources: Sequence[NodeIdT] = edges_or_src  # type: ignore[assignment]  # dst given selects the flat-list half of the union
        yield from _connected_components_by_node_id_split(node_ids, sources, dst)
    else:
        edges: Sequence[tuple[NodeIdT, NodeIdT]] = edges_or_src  # type: ignore[assignment]  # dst is None selects the edge-pair half of the union
        yield from _connected_components_by_node_id(node_ids, edges)


def connected_components_with_branch_ids(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    branch_ids: Sequence[BranchIdT],
) -> Generator[tuple[set[NodeIdT], set[BranchIdT]], None, None]:
    """
    Yield (node_id_set, branch_id_set) with original node IDs.

    Edges are pairs of original node IDs (not indices).
    """
    # Branch variant still uses index-based edges internally
    node_index_by_node_id = {node_id: node_index for node_index, node_id in enumerate(node_ids)}
    index_edges = [
        (node_index_by_node_id[first_node_id], node_index_by_node_id[second_node_id])
        for first_node_id, second_node_id in edges
    ]
    yield from _connected_components_with_branches_remapped(node_ids, index_edges, branch_ids)


def cycle_basis(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> list[list[NodeIdT]]:
    """Return a fundamental cycle basis as a list of cycles.

    Each cycle is a list of node IDs. The number of fundamental cycles
    equals m - n + c (circuit rank), where c is the number of connected
    components.
    """
    graph = Graph(node_ids, edges)
    return graph.cycle_basis()


def planar_embedding(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> PlanarEmbedding | None:
    """Return a planar embedding of the undirected graph, None if it is not planar, see ``Graph.planar_embedding``."""
    graph = Graph(node_ids, edges)
    return graph.planar_embedding()


def dag_longest_path(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    weights: list[float] | None = None,
) -> list[NodeIdT]:
    """Return the longest path in a DAG as a list of node IDs.

    Edges are treated as directed: (u, v) means u -> v.
    If weights are provided, edge weights determine path length.
    Raises ValueError if the graph contains a cycle.
    """
    graph = Graph(node_ids, edges, directed=True)
    return graph.dag_longest_path(weights)


# ── Phase 1: Structural graph primitives ──


def bridges(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> list[tuple[NodeIdT, NodeIdT]]:
    """Return bridge edges as (node_id, node_id) pairs."""
    return _bridges_by_node_id(node_ids, edges)


def articulation_points(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> set[NodeIdT]:
    """Return the set of articulation points."""
    return _articulation_points_by_node_id(node_ids, edges)


def biconnected_components(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> Generator[set[NodeIdT], None, None]:
    """Yield each biconnected component as a set of node IDs."""
    yield from _biconnected_components_by_node_id(node_ids, edges)


def bfs(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    source: NodeIdT,
) -> list[NodeIdT]:
    """Return nodes visited in BFS order from source. An unknown source raises ``ValueError``."""
    return _bfs_by_node_id(node_ids, edges, source)


# ── Phase 2: Weighted graph algorithms ──


def shortest_path(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    weights: list[float],
    source: NodeIdT,
    target: NodeIdT,
) -> list[NodeIdT]:
    """Return the shortest weighted path from source to target.

    Runs a bidirectional Dijkstra, so only a small part of a large graph is
    settled. Pass ``weights`` as a float64 buffer (a numpy ``float64`` array or
    ``array.array("d", ...)``) to hand it to C as is; a list of floats is
    converted element by element first, which costs more than the search.
    Weights must be at least 0: a negative one or NaN raises ``ValueError``;
    an edge at infinity is never passed. An unknown source raises
    ``ValueError``; an unknown target gives ``[]``.
    """
    _distance, path = _dijkstra_by_node_id(node_ids, edges, weights, source, target)
    return path


def shortest_path_lengths(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    weights: list[float],
    source: NodeIdT,
    cutoff: float | None = None,
) -> dict[NodeIdT, float]:
    """Return {node_id: distance} for all nodes reachable from source. Weights and source as in ``shortest_path``."""
    cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
    return _shortest_path_lengths_by_node_id(node_ids, edges, weights, source, cutoff_or_unbounded)


def multi_source_shortest_path_lengths(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    weights: list[float],
    sources: Sequence[NodeIdT],
    cutoff: float | None = None,
) -> dict[NodeIdT, float]:
    """Return {node_id: distance} from nearest source to each reachable node.

    Weights and each source as in ``shortest_path``.
    """
    cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
    return _multi_source_dijkstra_by_node_id(node_ids, edges, weights, sources, cutoff_or_unbounded)


def eccentricity(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    weights: list[float],
    source: NodeIdT,
) -> float:
    """Return the eccentricity of source (max shortest-path distance). Weights and source as in ``shortest_path``."""
    lengths = shortest_path_lengths(node_ids, edges, weights, source)
    return max(lengths.values())


def min_cost_flow(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    capacities: Sequence[int],
    costs: Sequence[int],
    supplies: Sequence[int],
) -> MinCostFlow | None:
    """Return the integral flow of least total cost, or ``None`` when no feasible flow exists.

    Edges are directed: (u, v) carries flow from u to v. See ``Graph.min_cost_flow``
    for the arguments and every special case.
    """
    return Graph(node_ids, edges, directed=True).min_cost_flow(capacities, costs, supplies)


# ── Phase 3: Composite algorithms ──


def two_edge_connected_components(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> Generator[set[NodeIdT], None, None]:
    """Yield 2-edge-connected components (bridges removed, then CC)."""
    bridge_set: set[tuple[NodeIdT, NodeIdT]] = set()
    for first_node_id, second_node_id in bridges(node_ids, edges):
        bridge_set.add((min(first_node_id, second_node_id), max(first_node_id, second_node_id)))

    non_bridge_edges = [
        (first_node_id, second_node_id)
        for first_node_id, second_node_id in edges
        if (min(first_node_id, second_node_id), max(first_node_id, second_node_id)) not in bridge_set
    ]
    yield from connected_components(node_ids, non_bridge_edges)


# ── Directed graph algorithms ──


def topological_sort(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> list[NodeIdT]:
    """Return nodes in topological order (Kahn's algorithm, C implementation).

    Edges are treated as directed: (u, v) means u -> v.
    Raises ValueError if the graph contains a cycle.
    """
    return _topological_sort_by_node_id(node_ids, edges)


def strongly_connected_components(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> Generator[set[NodeIdT], None, None]:
    """Yield each strongly connected component as a set of node IDs.

    Edges are treated as directed: (u, v) means u -> v.
    """
    graph = Graph(node_ids, edges, directed=True)
    yield from graph.strongly_connected_components()


def weakly_connected_components(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
) -> Generator[set[NodeIdT], None, None]:
    """Yield each weakly connected component as a set of node IDs.

    Edges are treated as directed but direction is ignored for connectivity.
    """
    graph = Graph(node_ids, edges, directed=True)
    yield from graph.weakly_connected_components()


def nodes_on_simple_paths(
    node_ids: Sequence[NodeIdT],
    edges: Sequence[tuple[NodeIdT, NodeIdT]],
    source: NodeIdT,
    targets: Sequence[NodeIdT],
) -> set[NodeIdT]:
    """Return all nodes on any simple path from source to any target.

    Uses the block-cut tree: finds biconnected components, builds the
    block-cut tree, then collects all nodes in blocks on the tree path
    from source to each target. An unknown source raises ``ValueError``.
    """
    if source not in node_ids:
        raise ValueError("source not in node_ids")  # noqa: TRY003 — the text bfs raises in C

    remaining_targets = set(targets)
    result: set[NodeIdT] = set()
    if source in remaining_targets:
        result.add(source)
        remaining_targets.discard(source)
    if not remaining_targets:
        return result

    blocks = list(biconnected_components(node_ids, edges))
    if not blocks:
        return result

    tree = _build_block_cut_tree(node_ids, blocks)
    return _collect_path_nodes(
        node_ids,
        blocks,
        tree,
        source,
        remaining_targets,
        result,
    )


def _build_block_cut_tree(
    node_ids: Sequence[object],
    blocks: list[set[BlockMemberT]],
) -> tuple[dict[BlockMemberT, list[int]], list[list[int]], dict[BlockMemberT, int]]:
    """Build block-cut tree from biconnected components.

    Returns (block_indices_by_node_id, tree_neighbors, tree_index_by_articulation_point).
    """
    block_count = len(blocks)
    block_indices_by_node_id: dict[BlockMemberT, list[int]] = {}
    for block_index, block in enumerate(blocks):
        for node_id in block:
            block_indices_by_node_id.setdefault(node_id, []).append(block_index)

    tree_index_by_articulation_point: dict[BlockMemberT, int] = {}
    next_tree_index = block_count
    for node_id, block_indices in block_indices_by_node_id.items():
        if len(block_indices) > 1:
            tree_index_by_articulation_point[node_id] = next_tree_index
            next_tree_index += 1

    tree_neighbors: list[list[int]] = [[] for _ in range(next_tree_index)]
    for block_index, block in enumerate(blocks):
        for node_id in block:
            if node_id in tree_index_by_articulation_point:
                tree_neighbors[block_index].append(tree_index_by_articulation_point[node_id])
                tree_neighbors[tree_index_by_articulation_point[node_id]].append(block_index)

    return block_indices_by_node_id, tree_neighbors, tree_index_by_articulation_point


@dataclass(frozen=True, slots=True)
class _Multi_terminalEdgeMember:
    """A multi-terminal edge as a member of a simple path block, distinct from every node id."""

    edge_index: int


def _collect_path_nodes(
    node_ids: Sequence[object],
    blocks: list[set[BlockMemberT]],
    tree: tuple[dict[BlockMemberT, list[int]], list[list[int]], dict[BlockMemberT, int]],
    source: BlockMemberT,
    targets: set[BlockMemberT],
    result: set[BlockMemberT],
) -> set[BlockMemberT]:
    """BFS on block-cut tree, trace paths, collect nodes."""
    block_indices_by_node_id, tree_neighbors, tree_index_by_articulation_point = tree
    block_count = len(blocks)

    def tree_index_of(node_id: BlockMemberT) -> int:
        if node_id in tree_index_by_articulation_point:
            return tree_index_by_articulation_point[node_id]
        block_indices = block_indices_by_node_id.get(node_id)
        return block_indices[0] if block_indices else -1

    source_tree_index = tree_index_of(source)
    if source_tree_index == -1:
        return result

    tree_node_count = len(tree_neighbors)
    tree_parent = [-1] * tree_node_count
    tree_parent[source_tree_index] = source_tree_index
    queue: deque[int] = deque([source_tree_index])
    while queue:
        tree_index = queue.popleft()
        for neighbor in tree_neighbors[tree_index]:
            if tree_parent[neighbor] == -1:
                tree_parent[neighbor] = tree_index
                queue.append(neighbor)

    for target in targets:
        target_tree_index = tree_index_of(target)
        if target_tree_index == -1 or tree_parent[target_tree_index] == -1:
            continue
        tree_index = target_tree_index
        while tree_index != source_tree_index:
            if tree_index < block_count:
                result.update(blocks[tree_index])
            tree_index = tree_parent[tree_index]
        if source_tree_index < block_count:
            result.update(blocks[source_tree_index])

    return result


# ── Graph class: parse once, run many algorithms ──


def _merged_branch_ids(
    base_branch_ids: Sequence[BranchIdT] | None,
    added_count: int,
    added_branch_ids: Sequence[BranchIdT] | None,
) -> list[BranchIdT] | None:
    """Branch ids of a rebuilt graph: base ids followed by the added ids."""
    if base_branch_ids is None:
        if added_branch_ids is not None:
            raise ValueError("added_branch_ids given but the base graph has no branch_ids")  # noqa: TRY003 — one clear sentence
        return None
    if added_count == 0:
        return list(base_branch_ids)
    if added_branch_ids is None or len(added_branch_ids) != added_count:
        raise ValueError(  # noqa: TRY003 — the count is the whole message
            f"added_branch_ids must hold {added_count} ids, one per added edge"
        )
    return [*base_branch_ids, *added_branch_ids]


def _rerouted_branch_ids(
    base_branch_ids: Sequence[BranchIdT] | None,
    edge_indices: Collection[int],
) -> list[BranchIdT] | None:
    """A rerouted edge keeps the branch id of the edge it replaces."""
    if base_branch_ids is None:
        return None
    return [base_branch_ids[edge_idx] for edge_idx in edge_indices]


def _is_in_and_out_form(edge: tuple[NodeIdT, NodeIdT], *, directed: bool) -> bool:
    """Whether a directed edge is written ``(in_nodes, out_nodes)`` rather than ``(u, v)``."""
    return directed and not isinstance(edge[0], int)


def _terminal_node_ids_of(edge: tuple[NodeIdT, NodeIdT], *, directed: bool) -> list[NodeIdT]:
    """The node id of every terminal of an edge as written for ``Graph()``, in terminal order."""
    if _is_in_and_out_form(edge, directed=directed):
        in_node_ids, out_node_ids = cast("tuple[Sequence[NodeIdT], Sequence[NodeIdT]]", edge)
        return [*in_node_ids, *out_node_ids]
    return list(edge)


def _with_terminal_node_ids(
    edge: tuple[NodeIdT, NodeIdT], terminal_node_ids: Sequence[NodeIdT], *, directed: bool
) -> tuple[NodeIdT, NodeIdT]:
    """The edge written as before, its terminals at the given node ids."""
    if _is_in_and_out_form(edge, directed=directed):
        in_terminal_count = len(cast("Sequence[NodeIdT]", edge[0]))
        return cast(
            "tuple[NodeIdT, NodeIdT]",
            (tuple(terminal_node_ids[:in_terminal_count]), tuple(terminal_node_ids[in_terminal_count:])),
        )
    return cast("tuple[NodeIdT, NodeIdT]", tuple(terminal_node_ids))


@dataclass(frozen=True)
class MinCostFlow:
    """A flow of least total cost: ``edge_flows`` holds one int64 per edge index, so parallel edges stay apart."""

    total_cost: int
    edge_flows: memoryview

    @classmethod
    def from_buffer(cls, raw: tuple[int, bytes] | None) -> MinCostFlow | None:
        """The result of ``min_cost_flow_ctx`` with its int64 byte buffer as a typed view."""
        return None if raw is None else cls(raw[0], memoryview(raw[1]).cast("q"))


@dataclass(frozen=True)
class ReductionLog:
    """Flat operation log of a node-preserving series-parallel reduction, as int32 views.

    The first eight fields hold one entry per operation, in the order the
    moves apply: ``op_kind`` is 0 for a leaf, 1 for a series merge, 2 for a
    parallel merge and 3 for a pendant deletion; ``left`` and ``right`` are
    child operation ids (-1 when absent); ``endpoint_u`` and ``endpoint_v``
    are the oriented endpoints of the virtual edge the operation produces
    (-1 when it produces none); ``interior_node`` is the node a series move
    eliminates or a pendant move removes; ``leaf_edge_index`` is the input
    edge index of a leaf; ``absorber`` is the neighbor a pendant move's
    payload moves to. A parallel merge of more than two edges is a left-deep
    chain of binary operations of which only the last carries endpoints.

    Every leaf precedes every move, one per input edge in edge index order, so
    the leaves are the operations below the first non-leaf one.

    ``residual_op``, ``residual_u`` and ``residual_v`` hold one entry per
    surviving edge: the operation that produced it and its two endpoint node
    indices. ``surviving_nodes`` holds the surviving node indices in
    increasing order.
    """

    op_kind: memoryview
    left: memoryview
    right: memoryview
    endpoint_u: memoryview
    endpoint_v: memoryview
    interior_node: memoryview
    leaf_edge_index: memoryview
    absorber: memoryview
    residual_op: memoryview
    residual_u: memoryview
    residual_v: memoryview
    surviving_nodes: memoryview

    @classmethod
    def from_buffers(cls, raw: tuple[bytes, ...]) -> ReductionLog:
        """The twelve int32 byte buffers of ``series_parallel_reduce_ctx`` as typed views."""
        return cls(*(memoryview(buffer).cast("i") for buffer in raw))


class ReductionState(Generic[NodeIdT, BranchIdT]):
    """Opaque handle on the mutable state of one node-preserving reduction.

    ``Graph.series_parallel_state`` builds the incidence structure of the
    masked graph once, with the components without a preserved node already gone, and
    every method below moves it one step without rebuilding anything. The
    caller drives the fixpoint itself and reads the operation log at the end.

    Move kinds are the ``ReductionLog`` operation kinds, named by the
    ``SERIES``, ``PARALLEL`` and ``PENDANT`` attributes. Nodes and edges are
    the node indices and edge slots of the state, never node ids.

    The handle carries the ``Graph`` it was built from, so it can never be
    paired with another one, and it goes inert on ``free``: every later call
    raises ``ValueError`` instead of touching released memory.
    """

    __slots__ = ("_capsule", "_graph")

    SERIES = 1
    PARALLEL = 2
    PENDANT = 3

    def __init__(self, graph: Graph[NodeIdT, BranchIdT], capsule: ReductionStateCapsule) -> None:
        self._graph = graph
        self._capsule = capsule

    @property
    def graph(self) -> Graph[NodeIdT, BranchIdT]:
        """The graph the state was built from."""
        return self._graph

    def __enter__(self) -> ReductionState[NodeIdT, BranchIdT]:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.free()

    def free(self) -> None:
        """Release the state. Idempotent only in that a second call raises ``ValueError``."""
        _sp_state_free(self._capsule)

    def next_move(self) -> tuple[int, int, int, int, int, int] | None:
        """The move at the next candidate node, pendant before series, or None when none applies.

        Reports ``(kind, node, edge_a, edge_b, neighbor_a, neighbor_b)``,
        the second edge and neighbor -1 for a pendant move. The node leaves
        the candidate queue whether or not the caller applies the move.
        """
        return _sp_next_move(self._capsule)

    def apply_move(self, move: tuple[int, int, int, int, int, int]) -> tuple[int, int]:
        """Apply one ``next_move`` result, returning ``(created_edge, parallel_pending)``.

        ``created_edge`` is the edge a series move produced and -1 for a
        pendant move; ``parallel_pending`` is 1 when its two endpoints now
        carry a mergeable parallel pair.
        """
        return _sp_apply_move(self._capsule, move)

    def pair_edges(self, from_node: int, to_node: int) -> bytes | None:
        """The live edges between one unprotected node pair as int32, or None when fewer than two."""
        return _sp_pair_edges(self._capsule, from_node, to_node)

    def apply_parallel(self, from_node: int, to_node: int, edges: bytes) -> int:
        """Replace the given edges between one node pair by a single edge, returning it."""
        return _sp_apply_parallel(self._capsule, from_node, to_node, edges)

    def batch_moves(self, kind: int) -> bytes | None:
        """Every currently applicable, mutually independent move of one kind, or None when none applies.

        A pendant or series kind reports five int32 per move, the node and the
        two edges and two neighbors of ``next_move``; a parallel kind reports
        one variable-length record per endpoint pair, the two endpoints, the
        member count and the member edges.

        Every call searches all nodes, so a loop over many small batches is
        quadratic, see ``pygraphc.reduction._structural_log_rounds``.
        """
        return _sp_batch_moves(self._capsule, kind)

    def apply_batch(self, kind: int, batch: bytes) -> None:
        """Apply every move of one ``batch_moves`` buffer, in buffer order."""
        _sp_apply_batch(self._capsule, kind, batch)

    def log(self) -> ReductionLog:
        """The operation log, the residual edges and the surviving nodes so far."""
        buffers = _sp_state_log(self._capsule)
        return ReductionLog.from_buffers(buffers)


@dataclass(frozen=True)
class PlanarEmbedding:
    """The cyclic order of the terminals around every node of a drawing without crossings, as int32 views.

    Edge ``e`` has terminal ``2 * e`` at its first and ``2 * e + 1`` at its
    second node, so ``terminal // 2`` is the edge and ``terminal ^ 1`` the
    opposite terminal, for a self-loop too. ``next_terminal`` holds, per
    terminal, the next one clockwise around the same node; which sense is
    called clockwise is a convention, what counts is that it is the same at
    every node. ``start_terminal`` holds, per node index, one terminal at the node.
    Both are -1 where there is nothing: at a node without an edge and for an
    edge that a view leaves out.

    ``terminal = next_terminal[terminal ^ 1]`` walks along the face beside a
    terminal and returns to it after one round.

    Parallel edges lie next to each other in reversed order at their two nodes,
    so neighbors among them bound a face of two edges; the two terminals of a
    self-loop are neighbors. The same node and edge sequence gives the same
    embedding in every process; which of several embeddings it is may change
    between versions.
    """

    start_terminal: memoryview
    next_terminal: memoryview

    @classmethod
    def from_buffers(cls, raw: tuple[bytes, bytes] | None) -> PlanarEmbedding | None:
        """The two int32 byte buffers of ``planar_embedding_ctx`` as typed views; None stays None."""
        if raw is None:
            return None
        start_terminals, next_terminals = raw
        return cls(memoryview(start_terminals).cast("i"), memoryview(next_terminals).cast("i"))


def _quotient_edge_views(
    buffers: tuple[bytes, bytes, bytes, bytes],
) -> tuple[memoryview, memoryview, memoryview, memoryview]:
    """The four int32 byte arrays of ``quotient_edges_ctx`` as typed views."""
    from_labels, to_labels, edge_indices, internal_edge_indices = buffers
    return (
        memoryview(from_labels).cast("i"),
        memoryview(to_labels).cast("i"),
        memoryview(edge_indices).cast("i"),
        memoryview(internal_edge_indices).cast("i"),
    )


_EXCLUDED_LABEL = -1
"""Component label of a node excluded from a view."""

_LARGE_COMPONENT_SHARE = 8
"""Above one member per this many nodes, a full label pass beats a ``find`` per member."""


def _node_index_of(graph: Graph[NodeIdT, BranchIdT], node_id: NodeIdT) -> int:
    """The index of a node id, without building the cached id map for a single lookup.

    The map costs about 79 MiB at 1,000,000 nodes, more than building every
    component peaks at, so a lookup that would be its only user scans the node
    ids instead. Four other methods share it, so a lookup on a graph one of
    them has touched is still a dict hit.
    """
    cached_node_index_by_node_id = graph._node_index_by_node_id
    try:
        return (
            graph._node_ids.index(node_id)
            if cached_node_index_by_node_id is None
            else cached_node_index_by_node_id[node_id]
        )
    except (ValueError, KeyError):
        raise ValueError(f"node {node_id} is not in the graph") from None  # noqa: TRY003 — the id is the whole message


def _connected_component_of(
    graph: Graph[NodeIdT, BranchIdT],
    node_id: NodeIdT,
    excluded_edges: bytearray | None,
    excluded_nodes: bytearray | None,
    excluded_terminals: bytearray | None = None,
) -> set[NodeIdT]:
    """The connected component containing one node, without building any other component.

    ``component_labels_ctx`` labels every node index with the smallest node
    index of its component, so the members are exactly the node indices
    carrying the requested node's label. ``bytes.count`` says in one C pass
    about how many there are, which picks how to collect them: a small
    component is found with ``bytes.find``, keeping the search for the next
    member in C, while a component of more than about an eighth of the graph
    is collected by one pass over every label, which by then is cheaper than a
    ``find`` per member. The count only chooses a strategy, so the straddling
    hits it may include cannot change the answer.

    A ``find`` hit that does not start on a four-byte boundary straddles two
    neighboring labels and is not a member. The search resumes at the next
    four-byte boundary rather than one byte on: every position it skips sits
    off a boundary, so it can only hold a straddling hit and no member is ever
    passed over.
    """
    labels = _component_labels_ctx(graph._graph_capsule, excluded_edges, excluded_nodes, excluded_terminals)
    return _component_of_labels(graph, node_id, labels)


def _component_of_labels(graph: Graph[NodeIdT, BranchIdT], node_id: NodeIdT, labels: bytes) -> set[NodeIdT]:
    """Members of ``node_id``'s component from one int32 label per node index, see ``_connected_component_of``."""
    node_ids = graph._node_ids
    node_index = _node_index_of(graph, node_id)
    label_values = memoryview(labels).cast("i")
    label_value = label_values[node_index]
    if label_value == _EXCLUDED_LABEL:
        raise ValueError(f"node {node_id} is excluded from this view")  # noqa: TRY003 — the id is the whole message
    label_bytes = labels[4 * node_index : 4 * node_index + 4]
    if labels.count(label_bytes) > len(node_ids) // _LARGE_COMPONENT_SHARE:
        return {node_ids[index] for index, value in enumerate(label_values) if value == label_value}
    component: set[NodeIdT] = set()
    position = labels.find(label_bytes)
    while position >= 0:
        if position % 4 == 0:
            component.add(node_ids[position // 4])
        position = labels.find(label_bytes, position + 4 - position % 4)
    return component


def _terminal_mask_unsupported(method_name: str) -> NotImplementedError:
    """The error of a method whose kernel does not read terminal masks yet (``docs/multi_terminal-decisions.md``)."""
    return NotImplementedError(f"{method_name} does not read terminal masks yet")


class Graph(Generic[NodeIdT, BranchIdT]):
    """Parsed graph that supports multiple algorithm calls without re-parsing.

    Parses node IDs and edges once into an internal C structure (IntMap + EdgeList
    + CSR adjacency list), then reuses that parsed state across all algorithm calls.
    Duplicate edges between the same node pair are allowed (multigraph support).

    Two calling conventions:
        Graph(node_ids, edges)                          — edges as pairs of node IDs
        Graph(node_ids, src, dst)                       — two flat lists of node IDs
        Graph(node_ids, edges, branch_ids=branch_ids)   — with branch IDs for exclusion

    The type parameters are the caller's node and branch id types, both bound
    to ``int``. Every result hands back the id objects that were passed in, so
    ``Graph[NodeId, BranchId]`` built from ``NewType`` ids returns those types.
    Without ``branch_ids`` the branch type parameter is ``int``.

    An edge is a tuple of node ids, one per terminal, and the position in the
    tuple is the terminal index; a pair is a two-terminal edge, and a directed edge is
    ``(u, v)`` or ``(in_nodes, out_nodes)``. The C core stores an edge with
    more than two terminals as its list of terminals, with no auxiliary nodes or edges.
    A terminal is active when its edge, the terminal and its node are unmasked, and an
    edge joins its active terminals; see the README section *Edges with terminals* and
    ``docs/multi_terminal-decisions.md`` for the full contract.
    """

    __slots__ = (
        "_graph_capsule",
        "_node_ids",
        "_edges",
        "_branch_ids",
        "_first_edge_index_by_branch_id",
        "_further_edge_indices_by_branch_id",
        "_node_index_by_node_id",
        "_directed",
        "_has_multi_terminal_edges",
        "_terminal_offsets",
        "_edge_indices_by_terminal_node_indices",
    )

    _graph_capsule: GraphCapsule[NodeIdT]
    _node_ids: Sequence[NodeIdT]
    _edges: Sequence[tuple[NodeIdT, NodeIdT]] | None
    _branch_ids: Sequence[BranchIdT] | None
    _first_edge_index_by_branch_id: dict[BranchIdT, int] | None
    _further_edge_indices_by_branch_id: dict[BranchIdT, list[int]] | None
    _node_index_by_node_id: dict[NodeIdT, int] | None
    _directed: bool
    _has_multi_terminal_edges: bool
    _terminal_offsets: memoryview | None
    _edge_indices_by_terminal_node_indices: dict[frozenset[int], list[EdgeIndex]] | None

    @overload
    def __init__(
        self: Graph[NodeIdT, int],
        node_ids: Sequence[NodeIdT],
        edges_or_src: Sequence[tuple[NodeIdT, NodeIdT]] | Sequence[NodeIdT],
        dst: Sequence[NodeIdT] | None = None,
        *,
        branch_ids: None = None,
        directed: bool = False,
    ) -> None: ...

    @overload
    def __init__(
        self,
        node_ids: Sequence[NodeIdT],
        edges_or_src: Sequence[tuple[NodeIdT, NodeIdT]] | Sequence[NodeIdT],
        dst: Sequence[NodeIdT] | None = None,
        *,
        branch_ids: Sequence[BranchIdT] | None = None,
        directed: bool = False,
    ) -> None: ...

    def __init__(
        self,
        node_ids: Sequence[NodeIdT],
        edges_or_src: Sequence[tuple[NodeIdT, NodeIdT]] | Sequence[NodeIdT],
        dst: Sequence[NodeIdT] | None = None,
        *,
        branch_ids: Sequence[BranchIdT] | None = None,
        directed: bool = False,
    ) -> None:
        self._node_ids = node_ids
        self._edges = edges_or_src if dst is None else None  # type: ignore[assignment]  # dst is None selects the edge-pair half of the union
        self._branch_ids = branch_ids
        self._first_edge_index_by_branch_id = None
        self._further_edge_indices_by_branch_id = None
        self._node_index_by_node_id = None
        self._directed = directed
        self._terminal_offsets = None
        self._edge_indices_by_terminal_node_indices = None
        self._graph_capsule = _parse_graph(node_ids, edges_or_src, dst, directed)
        self._has_multi_terminal_edges = _has_multi_terminal_edges(self._graph_capsule)
        if branch_ids is not None and len(branch_ids) != self.edge_count:
            raise ValueError(  # noqa: TRY003 — the two counts are the whole message
                f"branch_ids length {len(branch_ids)} does not match edge count {self.edge_count}"
            )

    @property
    def directed(self) -> bool:
        """True if the graph is directed."""
        return self._directed

    def _get_node_index_by_node_id(self) -> dict[NodeIdT, int]:
        """Lazily build and cache the node_id → internal index mapping."""
        if self._node_index_by_node_id is None:
            self._node_index_by_node_id = {node_id: node_index for node_index, node_id in enumerate(self._node_ids)}
        return self._node_index_by_node_id

    def _get_first_edge_index_by_branch_id(self) -> dict[BranchIdT, int]:
        """Lazily build and cache the branch_id → first edge index mapping.

        Several edges may carry the same branch id. The further indices of a
        repeated id are kept in ``_further_edge_indices_by_branch_id``, which stays
        empty in the common unique case so the build is one dict comprehension.
        """
        if self._first_edge_index_by_branch_id is None:
            if self._branch_ids is None:
                raise ValueError("no branch_ids")  # noqa: TRY003 — short, no custom class needed
            first: dict[BranchIdT, int] = {branch_id: edge_idx for edge_idx, branch_id in enumerate(self._branch_ids)}
            repeated: dict[BranchIdT, list[int]] = {}
            if len(first) != len(self._branch_ids):
                for edge_idx, branch_id in enumerate(self._branch_ids):
                    if first[branch_id] > edge_idx:
                        first[branch_id] = edge_idx
                    elif first[branch_id] != edge_idx:
                        repeated.setdefault(branch_id, []).append(edge_idx)
            self._first_edge_index_by_branch_id = first
            self._further_edge_indices_by_branch_id = repeated
        return self._first_edge_index_by_branch_id

    def _edge_indices_of_branches(self, branch_ids: Collection[BranchIdT]) -> list[int]:
        """Every edge index carrying one of the given branch ids."""
        first = self._get_first_edge_index_by_branch_id()
        edge_indices = [first[branch_id] for branch_id in branch_ids]
        repeated = self._further_edge_indices_by_branch_id or {}
        if repeated:
            for branch_id in branch_ids:
                edge_indices.extend(repeated.get(branch_id, ()))
        return edge_indices

    @property
    def edge_count(self) -> int:
        """Number of edges in the graph."""
        return _graph_edge_count(self._graph_capsule)

    @property
    def node_count(self) -> int:
        """Number of nodes in the graph."""
        return _graph_node_count(self._graph_capsule)

    @property
    def terminal_count(self) -> int:
        """Number of terminals over all edges; a two-terminal edge has two."""
        return int(_graph_shape(self._graph_capsule)[2])

    def _terminals_of(self, edge_index: int) -> range:
        """The flat indices of an edge's terminals, as terminal masks and per-terminal weights number them."""
        if not self._has_multi_terminal_edges:
            return range(2 * edge_index, 2 * edge_index + 2)
        if self._terminal_offsets is None:
            self._terminal_offsets = memoryview(_terminal_offsets(self._graph_capsule)).cast("i")
        return range(self._terminal_offsets[edge_index], self._terminal_offsets[edge_index + 1])

    @property
    def is_multigraph(self) -> bool:
        """True if two edges are parallel: their terminals sit at the same nodes.

        The terminal nodes compare as multisets, on a directed graph per side
        (in-terminals, out-terminals), so undirected (u, v) and (v, u) are parallel (D26).
        """
        terminal_nodes = memoryview(_terminal_nodes(self._graph_capsule)).cast("i")
        terminal_offsets = memoryview(_terminal_offsets(self._graph_capsule)).cast("i")
        seen: set[tuple[int, ...]] = set()
        if self._directed:
            out_terminal_offsets = memoryview(_out_terminal_offsets(self._graph_capsule)).cast("i")
            for start, split, stop in zip(
                terminal_offsets[:-1], out_terminal_offsets, terminal_offsets[1:], strict=True
            ):
                key = (*sorted(terminal_nodes[start:split]), -1, *sorted(terminal_nodes[split:stop]))
                if key in seen:
                    return True
                seen.add(key)
            return False
        for start, stop in pairwise(terminal_offsets):
            key = tuple(sorted(terminal_nodes[start:stop]))
            if key in seen:
                return True
            seen.add(key)
        return False

    def edge_indices(self, u: NodeIdT, v: NodeIdT) -> list[EdgeIndex]:
        """Return indices of edges between u and v (list, for multigraph support).

        For directed graphs, only matches edges where src=u and dst=v.
        """
        return _edge_indices_ctx(self._graph_capsule, u, v)

    def edge_indices_at(self, node_ids: Iterable[NodeIdT]) -> list[EdgeIndex]:
        """Indices of the edges whose terminals sit at exactly these nodes, ascending.

        Order and repeats of the node ids do not matter, nor does direction;
        an unknown node id matches no edge. Works on every graph.
        """
        node_index_by_node_id = self._get_node_index_by_node_id()
        try:
            terminal_node_indices = frozenset(node_index_by_node_id[node_id] for node_id in node_ids)
        except KeyError:
            return []
        return list(self._get_edge_indices_by_terminal_node_indices().get(terminal_node_indices, ()))

    def _get_edge_indices_by_terminal_node_indices(self) -> dict[frozenset[int], list[EdgeIndex]]:
        """Lazily build and cache the set of terminal node indices → edge indices mapping."""
        if self._edge_indices_by_terminal_node_indices is None:
            terminal_node_indices = memoryview(_terminal_nodes(self._graph_capsule)).cast("i")
            edge_indices_by_terminal_node_indices: dict[frozenset[int], list[EdgeIndex]] = {}
            for edge_index in range(self.edge_count):
                terminals = self._terminals_of(edge_index)
                key = frozenset(terminal_node_indices[terminals.start : terminals.stop])
                edge_indices_by_terminal_node_indices.setdefault(key, []).append(EdgeIndex(edge_index))
            self._edge_indices_by_terminal_node_indices = edge_indices_by_terminal_node_indices
        return self._edge_indices_by_terminal_node_indices

    def incident_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all edges incident to the given node, each once.

        An edge is incident when one of its terminals sits at the node and it
        joins that terminal to another (D24). For directed graphs, returns only
        outgoing edges (an in-terminal at node_id). Use
        ``incoming_edge_indices`` for incoming edges.
        """
        return _incident_edges_ctx(self._graph_capsule, node_id)

    def outgoing_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all outgoing edges (src=node_id). Directed graphs only."""
        self._require_directed("outgoing_edge_indices")
        return _incident_edges_ctx(self._graph_capsule, node_id)

    def incoming_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all incoming edges (dst=node_id). Directed graphs only."""
        self._require_directed("incoming_edge_indices")
        return _incoming_edges_ctx(self._graph_capsule, node_id)

    def neighbors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the nodes sharing an edge with the node, the node itself left out.

        Through an edge with three or more terminals every other terminal's node
        is a neighbor. For directed graphs, returns successors (outgoing neighbors).
        """
        return _neighbors_ctx(self._graph_capsule, node_id)

    def successors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the set of successor node IDs (outgoing neighbors). Directed graphs only."""
        self._require_directed("successors")
        return _neighbors_ctx(self._graph_capsule, node_id)

    def predecessors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the set of predecessor node IDs (incoming neighbors). Directed graphs only."""
        return _predecessors_ctx(self._graph_capsule, node_id)

    def degree(self, node_id: NodeIdT) -> int:
        """Return the number of terminals at the node of edges that join them to another terminal.

        A self-loop, and an edge with two terminals at the node, count twice (D24).
        For directed graphs, returns out-degree: the in-terminals at the node.
        """
        return _degree_ctx(self._graph_capsule, node_id)

    def out_degree(self, node_id: NodeIdT) -> int:
        """Return the out-degree of the node. Directed graphs only."""
        self._require_directed("out_degree")
        return _degree_ctx(self._graph_capsule, node_id)

    def in_degree(self, node_id: NodeIdT) -> int:
        """Return the in-degree of the node. Directed graphs only."""
        return _in_degree_ctx(self._graph_capsule, node_id)

    def without_edges(
        self,
        edge_indices: Collection[int],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a lightweight view with the given edges excluded."""
        return GraphView(self, edge_indices)

    def without_terminals(self, terminals: Collection[tuple[int, int]]) -> GraphView[NodeIdT, BranchIdT]:
        """View with the given ``(edge_index, terminal_index)`` terminals masked; the other terminals of their edges
        stay joined."""
        return GraphView(self, ()).without_terminals(terminals)

    def with_edges(
        self,
        added_edges: Sequence[tuple[NodeIdT, NodeIdT]],
        added_branch_ids: Sequence[BranchIdT] | None = None,
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a view with extra edges added (rebuilds CSR internally).

        The base graph is not modified. The rebuilt graph keeps every base
        edge at its original index and appends ``added_edges`` after them, so
        edge indices held by the caller stay valid. An added edge is written as
        for ``Graph()``, with any number of terminals, and its terminals follow
        the base terminals. New nodes referenced in
        ``added_edges`` are appended after the base nodes. When the base graph
        carries ``branch_ids``, ``added_branch_ids`` must supply one id per
        added edge. Requires edge-pair construction.
        """
        return GraphView._with_additions(
            self,
            excluded_edges=None,
            excluded_nodes=None,
            excluded_terminals=None,
            added_edges=added_edges,
            added_branch_ids=added_branch_ids,
        )

    def without_branches(
        self,
        branch_ids: Collection[BranchIdT],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a lightweight view with the given branches excluded by ID.

        Every edge carrying one of the ids is excluded. Requires the Graph to
        have been constructed with branch_ids.
        """
        return GraphView(self, self._edge_indices_of_branches(branch_ids))

    def without_nodes(
        self,
        node_ids: Collection[NodeIdT],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a lightweight view with the given nodes excluded.

        All edges incident to excluded nodes are also excluded.
        """
        return GraphView._from_excluded_nodes(self, node_ids)

    def split_node(
        self,
        node_id: NodeIdT,
        new_node_id: NodeIdT,
        edge_indices_to_new_node: Collection[int] = (),
        *,
        terminals_to_new_node: Collection[tuple[int, int]] = (),
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Split a node by moving terminals at it to a new node, see ``GraphView.split_node``."""
        return GraphView(self, ()).split_node(
            node_id, new_node_id, edge_indices_to_new_node, terminals_to_new_node=terminals_to_new_node
        )

    def all_edge_paths(
        self,
        source: NodeIdT,
        targets: NodeIdT | Collection[NodeIdT],
        cutoff: int | None = None,
        *,
        node_simple: bool = False,
        ignore_self_loops: bool = False,
    ) -> list[list[EdgeIndex]]:
        """Find all paths from source to targets using each edge at most once.

        Returns a list of paths. Each path is a list of edge indices, each
        sequence once. A path enters an edge at an active terminal and leaves at
        another (directed: an in-terminal to an out-terminal), so through a
        multi-terminal edge one sequence can stand for several node paths (D28).

        node_simple: if True, each node may be visited at most once per path
            (source counts as visited at initialization). Default False allows
            node revisits via different edges — relevant for multigraphs.

        ignore_self_loops: if True, no step returns to the node it left: a
            self-loop is never traversed, nor two terminals of one edge at a node.

        cutoff: maximum number of edges per path. None = no limit.

        An unknown or excluded source raises ``ValueError``; an unknown target is ignored.
        """
        target_node_ids = [targets] if isinstance(targets, int) else list(targets)
        cutoff_or_unbounded = cutoff if cutoff is not None else -1
        return _all_edge_paths_ctx(
            self._graph_capsule,
            source,
            target_node_ids,
            cutoff_or_unbounded,
            None,
            None,
            node_simple,
            ignore_self_loops,
        )

    def _require_undirected(self, method_name: str) -> None:
        if self._directed:
            raise TypeError(f"{method_name} is not defined for directed graphs")  # noqa: TRY003

    def _require_directed(self, method_name: str) -> None:
        if not self._directed:
            raise TypeError(f"{method_name} requires a directed graph")  # noqa: TRY003

    def connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each connected component as a set of original node IDs."""
        self._require_undirected("connected_components")
        yield from _connected_components_ctx(self._graph_capsule)

    def connected_component(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the connected component containing ``node_id`` as a set of node IDs.

        The single-component counterpart of ``connected_components``, and the
        cheaper call unless the graph is itself a single component. It shares
        the same O(n + m) label pass and then collects only the requested
        component, so at 1,000,000 nodes it runs 103x faster on a graph of
        singletons and 2.3x faster on a sparse graph with a giant component
        and a tail, but 4x slower when the whole graph is one component. Each
        call repeats the label pass, so wanting more than a handful of
        components is a job for ``connected_components()``. Raises
        ``ValueError`` if the node is not in the graph.
        """
        self._require_undirected("connected_component")
        return _connected_component_of(self, node_id, None, None)

    def connected_components_with_branch_ids(self) -> Generator[tuple[set[NodeIdT], set[BranchIdT]], None, None]:
        """Yield (node_id_set, branch_id_set) for each connected component.

        Requires the Graph to have been constructed with branch_ids.
        """
        self._require_undirected("connected_components_with_branch_ids")
        if self._branch_ids is None:
            raise ValueError("no branch_ids")  # noqa: TRY003 — short, no custom class needed
        yield from _connected_components_with_branches_ctx(self._graph_capsule, self._branch_ids)

    def strongly_connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each strongly connected component as a set of node IDs."""
        self._require_directed("strongly_connected_components")
        yield from _strongly_connected_components_ctx(self._graph_capsule)

    def weakly_connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each weakly connected component as a set of node IDs.

        Ignores edge direction — equivalent to undirected connected components.
        """
        self._require_directed("weakly_connected_components")
        yield from _connected_components_ctx(self._graph_capsule)

    def topological_sort(self) -> list[NodeIdT]:
        """Return nodes in topological order (Kahn's algorithm).

        Raises ValueError if the graph contains a cycle.
        """
        self._require_directed("topological_sort")
        return _topological_sort_ctx(self._graph_capsule)

    def bridges(self) -> list[tuple[NodeIdT, NodeIdT]]:
        """Return bridge edges as (node_id, node_id) pairs; on a graph with multi-terminal edges, see
        ``critical_edges``."""
        self._require_undirected("bridges")
        return _bridges_ctx(self._graph_capsule)

    def critical_edges(self) -> list[EdgeIndex]:
        """Indices of the edges whose removal disconnects some of their active terminals.

        On graphs of two-terminal edges these are the bridges. A multi-terminal edge is
        critical when removing it separates nodes of its terminals; an edge with at
        most one active terminal never is.
        """
        self._require_undirected("critical_edges")
        return _critical_edges_ctx(self._graph_capsule)

    def bridges_with_branch_ids(self) -> list[tuple[NodeIdT, NodeIdT, BranchIdT]]:
        """Return bridge edges as (node_id, node_id, branch_id) triples.

        Requires the Graph to have been constructed with branch_ids.
        """
        self._require_undirected("bridges_with_branch_ids")
        if self._branch_ids is None:
            raise ValueError("no branch_ids")  # noqa: TRY003 — short, no custom class needed
        bridge_list = self.bridges()
        result: list[tuple[NodeIdT, NodeIdT, BranchIdT]] = []
        for first_node_id, second_node_id in bridge_list:
            result.extend(
                (first_node_id, second_node_id, self._branch_ids[edge_idx])
                for edge_idx in self.edge_indices(first_node_id, second_node_id)
            )
        return result

    def articulation_points(self) -> set[NodeIdT]:
        """Return the set of articulation points."""
        self._require_undirected("articulation_points")
        return _articulation_points_ctx(self._graph_capsule)

    def biconnected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each biconnected component as a set of node IDs."""
        self._require_undirected("biconnected_components")
        yield from _biconnected_components_ctx(self._graph_capsule)

    def component_labels(self) -> memoryview:
        """Connected component label per node index as an int32 view, direction ignored.

        The label of a node is the smallest node index of its component, so
        one array replaces one set per component and no Python object is
        created per node.
        """
        result = _component_labels_ctx(self._graph_capsule)
        return memoryview(result).cast("i")

    def quotient_edges(self, labels: memoryview) -> tuple[memoryview, memoryview, memoryview, memoryview]:
        """Split the edges by the int32 label of their endpoints, one label per node index.

        Returns ``(from_labels, to_labels, edge_indices, internal_edge_indices)``
        as int32 views in edge index order: the crossing edges (different
        labels) as three parallel arrays and the internal edges (equal labels)
        by index. Edges at a node labelled -1 are neither. Raises ``ValueError``
        when the labels buffer does not hold one entry per node.
        """
        return _quotient_edge_views(_quotient_edges_ctx(self._graph_capsule, labels))

    def degrees(self) -> memoryview:
        """Degree per node index as an int32 view, as ``degree`` counts it; out-degree if directed."""
        result = _degrees_ctx(self._graph_capsule)
        return memoryview(result).cast("i")

    def series_parallel_reduce(
        self,
        preserved_mask: NodeMask,
        protected_mask: NodeMask,
        *,
        pendant_keep_mask: NodeMask | None = None,
        series_blocked_mask: NodeMask | None = None,
    ) -> ReductionLog:
        """Node-preserving series-parallel reduction as a flat operation log.

        Pendant deletion, series merge and parallel merge are applied to a
        fixpoint in increasing node index, self-loops take part in no move
        and leave with their node, and components without a preserved node go
        whole before any move. The four masks hold one byte per node index and
        mark membership by a non-zero byte; they are read as buffers, so a list
        of node ids is not a mask. A node in ``pendant_keep_mask`` takes no
        pendant move, one in ``series_blocked_mask`` no series move (parallel
        merges at it stay allowed, unlike ``protected_mask``). A missing
        ``protected_mask``, ``pendant_keep_mask`` or ``series_blocked_mask`` is
        the empty set; ``None`` in place of the preserved node mask raises
        ``TypeError``, because a reduction without a preserved node deletes every
        component. Undirected graphs only.
        """
        self._require_undirected("series_parallel_reduce")
        buffers = _series_parallel_reduce_ctx(
            self._graph_capsule, preserved_mask, protected_mask, None, None, pendant_keep_mask, series_blocked_mask
        )
        return ReductionLog.from_buffers(buffers)

    def series_parallel_state(
        self,
        preserved_mask: NodeMask,
        protected_mask: NodeMask,
        *,
        pendant_keep_mask: NodeMask | None = None,
        series_blocked_mask: NodeMask | None = None,
    ) -> ReductionState[NodeIdT, BranchIdT]:
        """Reduction state of this graph, with the components without a preserved node already gone.

        The four masks hold one byte per node index and mark membership by a
        non-zero byte, as in ``series_parallel_reduce``: a kept node takes no
        pendant move, a blocked one no series move. No move is applied: the
        caller drives the fixpoint through the returned handle. Undirected
        graphs only.
        """
        self._require_undirected("series_parallel_state")
        return ReductionState(
            self,
            _sp_state_new(
                self._graph_capsule, preserved_mask, protected_mask, None, None, pendant_keep_mask, series_blocked_mask
            ),
        )

    def bcc_edge_labels(self) -> memoryview:
        """Biconnected component id per edge index as an int32 view.

        The components are the blocks of ``biconnected_components``: an edge
        with three or more terminals lies in exactly one (D14, D27). Bridges are
        singleton components; self-loops and edges whose active terminals sit
        at fewer than two nodes belong to no component and get -1.
        """
        self._require_undirected("bcc_edge_labels")
        result = _biconnected_component_edge_labels_ctx(self._graph_capsule)
        return memoryview(result).cast("i")

    def cycle_basis(self) -> list[list[NodeIdT]]:
        """Return a fundamental cycle basis as a list of cycles.

        Each cycle is the node IDs of a Berge cycle: it passes through an edge
        from one terminal to another and uses every edge and node at most once
        (D25). The number of fundamental cycles is the cycle rank of the
        incidence graph, terminals - nodes - edges + components; on two-terminal
        edges that is m - n + c.
        """
        self._require_undirected("cycle_basis")
        return _cycle_basis_ctx(self._graph_capsule)

    def planar_embedding(self) -> PlanarEmbedding | None:
        """Return the cyclic order of the edges around every node of a planar drawing, None if the graph is not planar.

        Left-right planarity test, linear in nodes and edges. Parallel edges,
        self-loops, isolated nodes and several components are fine; see
        ``PlanarEmbedding`` for how to read the result. Undirected graphs of
        two-terminal edges only.
        """
        self._require_undirected("planar_embedding")
        return PlanarEmbedding.from_buffers(_planar_embedding_ctx(self._graph_capsule))

    def dag_longest_path(self, weights: list[float] | None = None) -> list[NodeIdT]:
        """Return the longest path in the DAG as a list of node IDs.

        If weights are provided, edge weights are used to determine path length.
        Otherwise all edges have unit weight.
        Raises ValueError if the graph contains a cycle.
        """
        self._require_directed("dag_longest_path")
        return _dag_longest_path_ctx(self._graph_capsule, weights)

    def bfs(self, source: NodeIdT) -> list[NodeIdT]:
        """Return nodes visited in BFS order from source. An unknown or excluded source raises ``ValueError``."""
        return _bfs_ctx(self._graph_capsule, source)

    def shortest_path(
        self,
        weights: list[float],
        source: NodeIdT,
        target: NodeIdT,
    ) -> list[NodeIdT]:
        """Return the shortest weighted path from source to target.

        Runs a bidirectional Dijkstra, so only a small part of a large graph is
        settled. One weight per edge, or one per terminal once an edge has more
        than two terminals; an edge then costs its entry terminal's weight plus its
        exit terminal's weight. Pass ``weights`` as a float64 buffer (a numpy
        ``float64`` array or ``array.array("d", ...)``) to hand it to C as is; a
        list of floats is converted element by element first, which costs more
        than the search. Weights must be at least 0, a terminal weight as long as
        every pass costs at least 0: else, and on NaN, ``ValueError``. An edge at
        infinity is never passed. An unknown or excluded source raises
        ``ValueError``; an unknown or excluded target gives ``[]``.
        """
        _distance, path = _dijkstra_ctx(self._graph_capsule, weights, source, target)
        return path

    def shortest_path_lengths(
        self,
        weights: list[float],
        source: NodeIdT,
        cutoff: float | None = None,
    ) -> dict[NodeIdT, float]:
        """Return {node_id: distance} for all nodes reachable from source.

        Weights and source as in ``shortest_path``.
        """
        cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
        return _shortest_path_lengths_ctx(self._graph_capsule, weights, source, cutoff_or_unbounded)

    def multi_source_shortest_path_lengths(
        self,
        weights: list[float],
        sources: Sequence[NodeIdT],
        cutoff: float | None = None,
    ) -> dict[NodeIdT, float]:
        """Return {node_id: distance} from nearest source to each reachable node.

        Weights and each source as in ``shortest_path``.
        """
        cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
        return _multi_source_dijkstra_ctx(self._graph_capsule, weights, sources, cutoff_or_unbounded)

    def eccentricity(self, weights: list[float], source: NodeIdT) -> float:
        """Return the eccentricity of source (max shortest-path distance).

        Weights and source as in ``shortest_path``.
        """
        lengths = self.shortest_path_lengths(weights, source)
        return max(lengths.values())

    def min_cost_flow(
        self,
        capacities: Sequence[int],
        costs: Sequence[int],
        supplies: Sequence[int],
    ) -> MinCostFlow | None:
        """Return the integral flow of least total cost, or ``None`` when no feasible flow exists.

        ``capacities`` and ``costs`` hold one integer per edge index, ``supplies`` one per
        node in the order of ``node_ids``. The flow of an edge lies between 0 and its capacity,
        and what leaves a node minus what enters it is its supply: positive at a source,
        negative at a sink. The same input gives the same flow in every process; which of
        several flows of least cost it is may change between versions.

        Pass int64 buffers (``array.array("q", ...)`` or a numpy ``int64`` array) to hand the
        numbers to C as they are; other sequences are converted element by element first.

        Costs may be negative; a cycle of negative cost, a self-loop included, then carries
        flow up to its capacities even without any supply. A self-loop of cost 0 or more
        stays empty. Every edge needs a finite capacity: for an edge without a bound, pass
        one no flow can exceed, such as the sum of the positive supplies when no cost is negative.

        Raises ``ValueError`` for a wrong length, a negative capacity or supplies that do not
        sum to 0. Raises ``OverflowError`` instead of overflowing 64-bit arithmetic: when all
        capacities and absolute supplies sum to 2**63 or more, when the largest absolute cost
        times (number of nodes + 1) exceeds 2**58, when a node price leaves its range, which
        takes costs close to that bound on long paths, or when the total cost exceeds int64.

        **Known superlinear**, n^1.6 to n^1.9: all flow has to travel far, to sinks at many
        different path costs. The algorithm opens the way to them one price level after the
        other, and each level costs a search. Example: on a narrow lattice, four long rows
        with random costs whose left half feeds the right half, 16,000 sinks have 11,000
        price levels. It takes 28 ms at 4,000 nodes, 0.36 s at 16,000 and 2.6 s at 64,000.
        ``test_flow_over_long_distances_is_superlinear_on_a_narrow_lattice`` proves it.
        """
        self._require_directed("min_cost_flow")
        return MinCostFlow.from_buffer(_min_cost_flow_ctx(self._graph_capsule, capacities, costs, supplies))

    def two_edge_connected_components(
        self,
    ) -> Generator[set[NodeIdT], None, None]:
        """Yield 2-edge-connected components: nodes that no single edge removal separates.

        Without multi-terminal edges these are the components left once every
        bridge is removed. A critical multi-terminal edge can lie on a cycle, so it
        is not removed whole; see ``_two_edge_connected_components_with_multi_terminal_edges``.
        """
        self._require_undirected("two_edge_connected_components")
        if self._has_multi_terminal_edges:
            yield from self._two_edge_connected_components_with_multi_terminal_edges()
            return
        critical_edge_indices = _critical_edges_ctx(self._graph_capsule)
        if not critical_edge_indices:
            yield from self.connected_components()
            return
        excluded_edges = bytearray(self.edge_count)
        for edge_index in critical_edge_indices:
            excluded_edges[edge_index] = 1
        yield from _connected_components_ctx(self._graph_capsule, excluded_edges)

    def _two_edge_connected_components_with_multi_terminal_edges(self) -> Generator[set[NodeIdT], None, None]:
        """Join the nodes of every block of nodes and multi-terminal edges that holds a cycle, and the ends of every
        two-terminal edge that is not critical.

        A block with at least three members gives any two of its nodes two
        paths through different edges; blocks are joined at shared nodes, never
        at a shared multi-terminal edge, whose removal separates them.
        """
        blocks, edge_indices_by_block_index = _simple_path_blocks_ctx(self._graph_capsule)
        representative_by_node_id: dict[NodeIdT, NodeIdT] = {node_id: node_id for node_id in self._node_ids}

        def representative_of(node_id: NodeIdT) -> NodeIdT:
            while representative_by_node_id[node_id] != node_id:
                representative_by_node_id[node_id] = representative_by_node_id[representative_by_node_id[node_id]]
                node_id = representative_by_node_id[node_id]
            return node_id

        def join(first_node_id: NodeIdT, second_node_id: NodeIdT) -> None:
            representative_by_node_id[representative_of(first_node_id)] = representative_of(second_node_id)

        for block_index, block in enumerate(blocks):
            if len(block) + len(edge_indices_by_block_index.get(block_index, ())) < 3:
                continue
            first_node_id, *other_node_ids = block
            for node_id in other_node_ids:
                join(first_node_id, node_id)
        critical_edge_indices = set(_critical_edges_ctx(self._graph_capsule))
        terminal_node_indices = memoryview(_terminal_nodes(self._graph_capsule)).cast("i")
        for edge_index in range(self.edge_count):
            terminals = self._terminals_of(edge_index)
            if len(terminals) == 2 and edge_index not in critical_edge_indices:
                join(
                    self._node_ids[terminal_node_indices[terminals.start]],
                    self._node_ids[terminal_node_indices[terminals.start + 1]],
                )
        components: dict[NodeIdT, set[NodeIdT]] = {}
        for node_id in self._node_ids:
            components.setdefault(representative_of(node_id), set()).add(node_id)
        yield from components.values()

    def nodes_on_simple_paths(
        self,
        source: NodeIdT,
        targets: Sequence[NodeIdT],
    ) -> set[NodeIdT]:
        """Return all nodes on any simple path from source to any target.

        A simple path visits each node and each multi-terminal edge at most once,
        entering and leaving an edge through one terminal each, so the block-cut
        tree is built over nodes and multi-terminal edges alike. An unknown source
        raises ``ValueError``.
        """
        self._require_undirected("nodes_on_simple_paths")
        if source not in self._node_ids:
            raise ValueError("source not in node_ids")  # noqa: TRY003 — the text bfs raises in C

        remaining_targets = set(targets)
        result: set[NodeIdT] = set()
        if source in remaining_targets:
            result.add(source)
            remaining_targets.discard(source)
        if not remaining_targets:
            return result

        node_blocks, edge_indices_by_block_index = _simple_path_blocks_ctx(self._graph_capsule)
        blocks = cast(list[set[NodeIdT | _Multi_terminalEdgeMember]], node_blocks)
        for block_index, edge_indices in edge_indices_by_block_index.items():
            blocks[block_index].update(map(_Multi_terminalEdgeMember, edge_indices))
        if not blocks:
            return result

        tree = _build_block_cut_tree(self._node_ids, blocks)
        members = _collect_path_nodes(self._node_ids, blocks, tree, source, set(remaining_targets), set(result))
        if not self._has_multi_terminal_edges:
            return members  # type: ignore[return-value]  # without multi-terminal edges every member is a node id
        return {member for member in members if not isinstance(member, _Multi_terminalEdgeMember)}


def _require_edge_index(edge_index: int, edge_count: int) -> None:
    """Refuse an index without an edge; a negative one does not count from the end."""
    if not 0 <= edge_index < edge_count:
        raise IndexError(f"there is no edge {edge_index}, the edge count is {edge_count}")  # noqa: TRY003 — the index is the message


def _exclude_edges(excluded_edges: bytearray, edge_indices: Collection[int]) -> None:
    """Mark the edges in the mask, one byte per edge."""
    edge_count = len(excluded_edges)
    for edge_index in edge_indices:
        _require_edge_index(edge_index, edge_count)
        excluded_edges[edge_index] = 1


class GraphView(Generic[NodeIdT, BranchIdT]):
    """Lightweight view of a Graph with excluded edges and/or nodes.

    Shares the base graph's parsed data (IntMap, CSR). Holds a
    bytearray of excluded edges and optional bytearrays of excluded nodes and
    excluded terminals (one byte per terminal, see ``Graph.terminal_count``).

    Edges are identified by their index in the original edge list
    (the order in which they were passed to ``Graph()``). A rebuild through
    ``with_edges`` or ``split_node`` keeps every base edge at its index,
    keeps excluded edges and nodes masked, and appends added edges and new
    nodes, so indices and branch ids stay valid across rebuilds.
    """

    __slots__ = ("_graph", "_excluded_edges", "_rebuilt_graph", "_excluded_nodes", "_excluded_terminals")

    def __init__(
        self,
        graph: Graph[NodeIdT, BranchIdT],
        excluded_edge_indices: Collection[int],
    ) -> None:
        self._graph = graph
        self._excluded_edges = bytearray(graph.edge_count)
        _exclude_edges(self._excluded_edges, excluded_edge_indices)
        self._rebuilt_graph: Graph[NodeIdT, BranchIdT] | None = None
        self._excluded_nodes: bytearray | None = None
        self._excluded_terminals: bytearray | None = None

    @classmethod
    def _from_excluded_edges(
        cls, graph: Graph[NodeIdT, BranchIdT], excluded_edges: bytearray
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a view from an existing excluded-edges bytearray (no copy)."""
        view = object.__new__(cls)
        view._graph = graph
        view._excluded_edges = excluded_edges
        view._rebuilt_graph = None
        view._excluded_nodes = None
        view._excluded_terminals = None
        return view

    @classmethod
    def _from_excluded_nodes(
        cls,
        graph: Graph[NodeIdT, BranchIdT],
        excluded_node_ids: Collection[NodeIdT],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a view excluding the given nodes (and their incident edges)."""
        node_index_by_node_id = graph._get_node_index_by_node_id()
        excluded_nodes = bytearray(graph.node_count)
        for node_id in excluded_node_ids:
            node_index = node_index_by_node_id.get(node_id)
            if node_index is not None:
                excluded_nodes[node_index] = 1
        view = object.__new__(cls)
        view._graph = graph
        view._excluded_edges = bytearray(graph.edge_count)
        view._rebuilt_graph = None
        view._excluded_nodes = excluded_nodes
        view._excluded_terminals = None
        return view

    @classmethod
    def _with_additions(
        cls,
        base: Graph[NodeIdT, BranchIdT],
        *,
        excluded_edges: bytearray | None,
        excluded_nodes: bytearray | None,
        excluded_terminals: bytearray | None,
        added_edges: Sequence[tuple[NodeIdT, NodeIdT]],
        added_branch_ids: Sequence[BranchIdT] | None,
        added_excluded_terminals: bytearray | None = None,
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Rebuild with every base edge kept at its index and added edges appended.

        Excluded edges, nodes and terminals stay masked in the new view instead
        of being compacted away, which keeps edge, node and terminal indices and
        branch ids of the base graph valid on the rebuilt view. The terminals of
        the added edges follow, masked as ``added_excluded_terminals`` says.
        """
        base_edges = base._edges
        if base_edges is None:
            raise ValueError("with_edges requires edge-pair construction")  # noqa: TRY003 — one clear sentence
        merged_edges: list[tuple[NodeIdT, NodeIdT]] = [*base_edges, *added_edges]

        merged_nodes: list[NodeIdT] = list(base._node_ids)
        known: set[NodeIdT] = set(base._node_ids)
        directed = base._directed
        for added_edge in added_edges:
            terminal_node_ids = (
                _terminal_node_ids_of(added_edge, directed=True)
                if directed and not isinstance(added_edge[0], int)
                else added_edge
            )
            for node_id in terminal_node_ids:
                if node_id not in known:
                    known.add(node_id)
                    merged_nodes.append(node_id)

        merged_branch_ids = _merged_branch_ids(base._branch_ids, len(added_edges), added_branch_ids)
        rebuilt = Graph(merged_nodes, merged_edges, branch_ids=merged_branch_ids, directed=base._directed)

        view = object.__new__(cls)
        view._graph = rebuilt
        base_edge_mask = bytearray(excluded_edges) if excluded_edges is not None else bytearray(base.edge_count)
        view._excluded_edges = base_edge_mask + bytearray(len(added_edges))
        view._rebuilt_graph = rebuilt  # prevent GC
        view._excluded_nodes = (
            bytearray(excluded_nodes) + bytearray(len(merged_nodes) - base.node_count)
            if excluded_nodes is not None
            else None
        )
        added_terminal_count = rebuilt.terminal_count - base.terminal_count
        view._excluded_terminals = (
            (excluded_terminals if excluded_terminals is not None else bytearray(base.terminal_count))
            + (added_excluded_terminals if added_excluded_terminals is not None else bytearray(added_terminal_count))
            if excluded_terminals is not None or added_excluded_terminals is not None
            else None
        )
        return view

    def with_edges(
        self,
        added_edges: Sequence[tuple[NodeIdT, NodeIdT]],
        added_branch_ids: Sequence[BranchIdT] | None = None,
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a new view adding extra edges to this view.

        The exclusions of this view are kept, masked terminals included. Base
        edges keep their indices and the added edges are appended, see
        ``Graph.with_edges``.
        """
        return GraphView._with_additions(
            self._graph,
            excluded_edges=self._excluded_edges,
            excluded_nodes=self._excluded_nodes,
            excluded_terminals=self._excluded_terminals,
            added_edges=added_edges,
            added_branch_ids=added_branch_ids,
        )

    def without_nodes(
        self,
        node_ids: Collection[NodeIdT],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a new view also excluding the given nodes."""
        node_index_by_node_id = self._graph._get_node_index_by_node_id()
        excluded_nodes = bytearray(self._excluded_nodes) if self._excluded_nodes else bytearray(self._graph.node_count)
        for node_id in node_ids:
            node_index = node_index_by_node_id.get(node_id)
            if node_index is not None:
                excluded_nodes[node_index] = 1
        view = object.__new__(GraphView)
        view._graph = self._graph
        view._excluded_edges = bytearray(self._excluded_edges)
        view._rebuilt_graph = self._rebuilt_graph
        view._excluded_nodes = excluded_nodes
        view._excluded_terminals = bytearray(self._excluded_terminals) if self._excluded_terminals is not None else None
        return view

    def without_branches(
        self,
        branch_ids: Collection[BranchIdT],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a new view also excluding the given branches by ID.

        Every edge carrying one of the ids is excluded. Requires the base
        Graph to have been constructed with branch_ids.
        """
        return self.without_edges(self._graph._edge_indices_of_branches(branch_ids))

    def without_edges(
        self,
        edge_indices: Collection[int],
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Create a new view also excluding the given edges."""
        new_excluded_edges = bytearray(self._excluded_edges)
        _exclude_edges(new_excluded_edges, edge_indices)
        view = object.__new__(GraphView)
        view._graph = self._graph
        view._excluded_edges = new_excluded_edges
        view._rebuilt_graph = self._rebuilt_graph
        view._excluded_nodes = bytearray(self._excluded_nodes) if self._excluded_nodes else None
        view._excluded_terminals = bytearray(self._excluded_terminals) if self._excluded_terminals is not None else None
        return view

    def without_terminals(self, terminals: Collection[tuple[int, int]]) -> GraphView[NodeIdT, BranchIdT]:
        """Create a new view also excluding the given ``(edge_index, terminal_index)`` terminals.

        A masked terminal detaches only its node from its edge; the other terminals
        stay joined, and a two-terminal edge left with one active terminal joins nothing.
        """
        view = self.without_edges(())
        excluded_terminals = (
            view._excluded_terminals if view._excluded_terminals is not None else bytearray(self._graph.terminal_count)
        )
        for edge_index, terminal_index in terminals:
            _require_edge_index(edge_index, self._graph.edge_count)
            edge_terminals = self._graph._terminals_of(edge_index)
            if not 0 <= terminal_index < len(edge_terminals):
                raise IndexError(f"edge {edge_index} has no terminal {terminal_index}")  # noqa: TRY003 — the indices are the message
            excluded_terminals[edge_terminals[terminal_index]] = 1
        view._excluded_terminals = excluded_terminals
        return view

    def _has_masked_terminal(self, edge_index: int) -> bool:
        excluded_terminals = self._excluded_terminals
        return excluded_terminals is not None and any(
            excluded_terminals[terminal] for terminal in self._graph._terminals_of(edge_index)
        )

    def _masks(self) -> tuple[bytearray, bytearray | None, bytearray | None]:
        """Edge, node and terminal masks, in the order the _core kernels take them.

        The per-node queries pass the three attributes directly: building this tuple
        costs about 40 ns, half of a query.
        """
        return self._excluded_edges, self._excluded_nodes, self._excluded_terminals

    def _require_undirected(self, method_name: str) -> None:
        if self._graph._directed:
            raise TypeError(f"{method_name} is not defined for directed graphs")  # noqa: TRY003

    def _require_directed(self, method_name: str) -> None:
        if not self._graph._directed:
            raise TypeError(f"{method_name} requires a directed graph")  # noqa: TRY003

    def incident_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all non-excluded edges incident to the given node, see ``Graph.incident_edge_indices``.

        For directed graphs, returns only outgoing edges (src=node_id).
        """
        return _incident_edges_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def outgoing_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all non-excluded outgoing edges. Directed graphs only."""
        self._require_directed("outgoing_edge_indices")
        return self.incident_edge_indices(node_id)

    def incoming_edge_indices(self, node_id: NodeIdT) -> list[EdgeIndex]:
        """Return indices of all non-excluded incoming edges. Directed graphs only."""
        return _incoming_edges_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def neighbors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the set of neighbor node IDs, respecting edge and node exclusions.

        For directed graphs, returns successors (outgoing neighbors).
        """
        return _neighbors_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def successors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the set of successor node IDs. Directed graphs only."""
        self._require_directed("successors")
        return self.neighbors(node_id)

    def predecessors(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the set of predecessor node IDs. Directed graphs only."""
        return _predecessors_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def degree(self, node_id: NodeIdT) -> int:
        """Return the degree of the node under the masks, see ``Graph.degree``.

        For directed graphs, returns out-degree.
        """
        return _degree_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def out_degree(self, node_id: NodeIdT) -> int:
        """Return the out-degree of the node. Directed graphs only."""
        self._require_directed("out_degree")
        return self.degree(node_id)

    def in_degree(self, node_id: NodeIdT) -> int:
        """Return the in-degree of the node. Directed graphs only."""
        return _in_degree_ctx(
            self._graph._graph_capsule, node_id, self._excluded_edges, self._excluded_nodes, self._excluded_terminals
        )

    def bridges_with_branch_ids(self) -> list[tuple[NodeIdT, NodeIdT, BranchIdT]]:
        """Return bridge edges as (node_id, node_id, branch_id) triples.

        Requires the base Graph to have been constructed with branch_ids.
        """
        self._require_undirected("bridges_with_branch_ids")
        if self._graph._branch_ids is None:
            raise ValueError("no branch_ids")  # noqa: TRY003 — short, no custom class needed
        bridge_list = self.bridges()
        result: list[tuple[NodeIdT, NodeIdT, BranchIdT]] = []
        for first_node_id, second_node_id in bridge_list:
            result.extend(
                (first_node_id, second_node_id, self._graph._branch_ids[edge_idx])
                for edge_idx in self._graph.edge_indices(first_node_id, second_node_id)
                if not self._excluded_edges[edge_idx] and not self._has_masked_terminal(edge_idx)
            )
        return result

    def split_node(
        self,
        node_id: NodeIdT,
        new_node_id: NodeIdT,
        edge_indices_to_new_node: Collection[int] = (),
        *,
        terminals_to_new_node: Collection[tuple[int, int]] = (),
    ) -> GraphView[NodeIdT, BranchIdT]:
        """Split a node by moving terminals at it to a new node.

        An edge in ``edge_indices_to_new_node`` moves every terminal it has at
        the node, so a self-loop moves whole; an ``(edge_index, terminal_index)``
        in ``terminals_to_new_node`` moves that one terminal (D26). Each moved
        edge is masked and appended rerouted, keeping its branch id and masked
        terminals; the other edges of the node stay.
        """
        edges = self._graph._edges
        if edges is None:
            raise ValueError("split_node requires edge-pair construction")  # noqa: TRY003
        node_index_by_node_id = self._graph._get_node_index_by_node_id()
        if node_id not in node_index_by_node_id:
            raise ValueError(f"node {node_id} is not in the graph")  # noqa: TRY003
        if new_node_id in node_index_by_node_id:
            raise ValueError(f"node {new_node_id} already exists in the graph")  # noqa: TRY003
        directed = self._graph._directed
        moved_terminal_indices_by_edge_index = self._moved_terminal_indices(
            node_id, edge_indices_to_new_node, terminals_to_new_node
        )
        rerouted_edges = [
            _with_terminal_node_ids(
                edges[edge_index],
                [
                    new_node_id if terminal_index in moved_terminal_indices else terminal_node_id
                    for terminal_index, terminal_node_id in enumerate(
                        _terminal_node_ids_of(edges[edge_index], directed=directed)
                    )
                ],
                directed=directed,
            )
            for edge_index, moved_terminal_indices in moved_terminal_indices_by_edge_index.items()
        ]
        moved_edge_indices = list(moved_terminal_indices_by_edge_index)
        excluded_terminals = self._excluded_terminals
        moved_terminal_ranges = [self._graph._terminals_of(edge_index) for edge_index in moved_edge_indices]
        return GraphView._with_additions(
            self._graph,
            excluded_edges=self.without_edges(moved_edge_indices)._excluded_edges,
            excluded_nodes=self._excluded_nodes,
            excluded_terminals=excluded_terminals,
            added_edges=rerouted_edges,
            added_branch_ids=_rerouted_branch_ids(self._graph._branch_ids, moved_edge_indices),
            added_excluded_terminals=(
                bytearray().join(
                    excluded_terminals[terminals.start : terminals.stop] for terminals in moved_terminal_ranges
                )
                if excluded_terminals is not None
                else None
            ),
        )

    def _moved_terminal_indices(
        self,
        node_id: NodeIdT,
        edge_indices_to_new_node: Collection[int],
        terminals_to_new_node: Collection[tuple[int, int]],
    ) -> dict[int, set[int]]:
        """The terminal indices ``split_node`` moves, by edge index in request order.

        Raises on an edge or terminal not at the node.
        """
        edges = cast("Sequence[tuple[NodeIdT, NodeIdT]]", self._graph._edges)
        directed = self._graph._directed
        moved_terminal_indices_by_edge_index: dict[int, set[int]] = {}
        for edge_index in edge_indices_to_new_node:
            _require_edge_index(edge_index, len(edges))
            terminal_node_ids = _terminal_node_ids_of(edges[edge_index], directed=directed)
            terminal_indices_at_node = {
                terminal_index
                for terminal_index, terminal_node_id in enumerate(terminal_node_ids)
                if terminal_node_id == node_id
            }
            if not terminal_indices_at_node:
                raise ValueError(f"edge {edge_index} {edges[edge_index]} is not incident to node {node_id}")  # noqa: TRY003
            moved_terminal_indices_by_edge_index.setdefault(edge_index, set()).update(terminal_indices_at_node)
        for edge_index, terminal_index in terminals_to_new_node:
            _require_edge_index(edge_index, len(edges))
            terminal_node_ids = _terminal_node_ids_of(edges[edge_index], directed=directed)
            if not 0 <= terminal_index < len(terminal_node_ids):
                raise IndexError(f"edge {edge_index} has no terminal {terminal_index}")  # noqa: TRY003 — the indices are the message
            if terminal_node_ids[terminal_index] != node_id:
                raise ValueError(f"terminal {terminal_index} of edge {edge_index} is not incident to node {node_id}")  # noqa: TRY003
            moved_terminal_indices_by_edge_index.setdefault(edge_index, set()).add(terminal_index)
        return moved_terminal_indices_by_edge_index

    def all_edge_paths(
        self,
        source: NodeIdT,
        targets: NodeIdT | Collection[NodeIdT],
        cutoff: int | None = None,
        *,
        node_simple: bool = False,
        ignore_self_loops: bool = False,
    ) -> list[list[EdgeIndex]]:
        """Find all paths from source to targets using each edge at most once.

        Returns a list of paths. Each path is a list of edge indices, see
        ``Graph.all_edge_paths``. Respects excluded edges, nodes and terminals.

        node_simple: if True, each node may be visited at most once per path.
        ignore_self_loops: if True, no step returns to the node it left.
        An unknown or excluded source raises ``ValueError``; an unknown target is ignored.
        """
        target_node_ids = [targets] if isinstance(targets, int) else list(targets)
        cutoff_or_unbounded = cutoff if cutoff is not None else -1
        return _all_edge_paths_ctx(
            self._graph._graph_capsule,
            source,
            target_node_ids,
            cutoff_or_unbounded,
            self._excluded_edges,
            self._excluded_nodes,
            node_simple,
            ignore_self_loops,
            self._excluded_terminals,
        )

    def connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each connected component as a set of original node IDs."""
        self._require_undirected("connected_components")
        yield from _connected_components_ctx(self._graph._graph_capsule, *self._masks())

    def connected_component(self, node_id: NodeIdT) -> set[NodeIdT]:
        """Return the connected component containing ``node_id``, see ``Graph.connected_component``.

        Excluded edges do not connect. A node excluded from the view belongs
        to no component and raises ``ValueError``, as does an unknown node.
        """
        self._require_undirected("connected_component")
        return _connected_component_of(self._graph, node_id, *self._masks())

    def connected_components_with_branch_ids(self) -> Generator[tuple[set[NodeIdT], set[BranchIdT]], None, None]:
        """Yield (node_id_set, branch_id_set) for each connected component.

        Requires the base Graph to have been constructed with branch_ids.

        An edge joins its active terminals and belongs to the component of its
        active terminals: an excluded edge, or one whose terminals are all masked or
        at excluded nodes, belongs to no component. Excluded nodes leave the
        node sets.
        """
        self._require_undirected("connected_components_with_branch_ids")
        if self._graph._branch_ids is None:
            raise ValueError("no branch_ids")  # noqa: TRY003 — short, no custom class needed
        yield from _connected_components_with_branches_ctx(
            self._graph._graph_capsule, self._graph._branch_ids, *self._masks()
        )

    def strongly_connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each strongly connected component as a set of node IDs."""
        self._require_directed("strongly_connected_components")
        yield from _strongly_connected_components_ctx(self._graph._graph_capsule, *self._masks())

    def weakly_connected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each weakly connected component as a set of node IDs."""
        self._require_directed("weakly_connected_components")
        yield from _connected_components_ctx(self._graph._graph_capsule, *self._masks())

    def topological_sort(self) -> list[NodeIdT]:
        """Return nodes in topological order (Kahn's algorithm).

        Raises ValueError if the graph contains a cycle.
        """
        self._require_directed("topological_sort")
        return _topological_sort_ctx(self._graph._graph_capsule, *self._masks())

    def bridges(self) -> list[tuple[NodeIdT, NodeIdT]]:
        """Return bridge edges as (node_id, node_id) pairs."""
        self._require_undirected("bridges")
        return _bridges_ctx(self._graph._graph_capsule, *self._masks())

    def critical_edges(self) -> list[EdgeIndex]:
        """Indices of the edges whose removal disconnects some of their active terminals, see
        ``Graph.critical_edges``."""
        self._require_undirected("critical_edges")
        return _critical_edges_ctx(self._graph._graph_capsule, *self._masks())

    def articulation_points(self) -> set[NodeIdT]:
        """Return the set of articulation points."""
        self._require_undirected("articulation_points")
        return _articulation_points_ctx(self._graph._graph_capsule, *self._masks())

    def biconnected_components(self) -> Generator[set[NodeIdT], None, None]:
        """Yield each biconnected component as a set of node IDs."""
        self._require_undirected("biconnected_components")
        yield from _biconnected_components_ctx(self._graph._graph_capsule, *self._masks())

    def component_labels(self) -> memoryview:
        """Connected component label per node index as an int32 view, see ``Graph.component_labels``.

        Excluded edges do not connect and excluded nodes are labelled -1.
        """
        result = _component_labels_ctx(self._graph._graph_capsule, *self._masks())
        return memoryview(result).cast("i")

    def quotient_edges(self, labels: memoryview) -> tuple[memoryview, memoryview, memoryview, memoryview]:
        """Split the unmasked edges by endpoint label, see ``Graph.quotient_edges``; excluded edges are skipped."""
        if self._excluded_terminals is not None:
            raise _terminal_mask_unsupported("quotient_edges")
        return _quotient_edge_views(_quotient_edges_ctx(self._graph._graph_capsule, labels, self._excluded_edges))

    def series_parallel_reduce(
        self,
        preserved_mask: NodeMask,
        protected_mask: NodeMask,
        *,
        pendant_keep_mask: NodeMask | None = None,
        series_blocked_mask: NodeMask | None = None,
    ) -> ReductionLog:
        """Reduce under the view's masks, see ``Graph.series_parallel_reduce``; excluded nodes and edges never move."""
        if self._excluded_terminals is not None:
            raise _terminal_mask_unsupported("series_parallel_reduce")
        self._require_undirected("series_parallel_reduce")
        buffers = _series_parallel_reduce_ctx(
            self._graph._graph_capsule,
            preserved_mask,
            protected_mask,
            self._excluded_edges,
            self._excluded_nodes,
            pendant_keep_mask,
            series_blocked_mask,
        )
        return ReductionLog.from_buffers(buffers)

    def degrees(self) -> memoryview:
        """Degree per node index as an int32 view under the masks, see ``Graph.degrees``; excluded nodes get 0."""
        result = _degrees_ctx(self._graph._graph_capsule, *self._masks())
        return memoryview(result).cast("i")

    def bcc_edge_labels(self) -> memoryview:
        """Biconnected component id per edge index under the masks, see ``Graph.bcc_edge_labels``.

        Excluded edges and edges at an excluded node get -1.
        """
        self._require_undirected("bcc_edge_labels")
        result = _biconnected_component_edge_labels_ctx(self._graph._graph_capsule, *self._masks())
        return memoryview(result).cast("i")

    def cycle_basis(self) -> list[list[NodeIdT]]:
        """Return a fundamental cycle basis under the masks, see ``Graph.cycle_basis``."""
        self._require_undirected("cycle_basis")
        return _cycle_basis_ctx(self._graph._graph_capsule, *self._masks())

    def planar_embedding(self) -> PlanarEmbedding | None:
        """Return a planar embedding under the masks, see ``Graph.planar_embedding``.

        Left out are excluded edges, edges at an excluded node and edges with a masked terminal.
        """
        self._require_undirected("planar_embedding")
        return PlanarEmbedding.from_buffers(_planar_embedding_ctx(self._graph._graph_capsule, *self._masks()))

    def dag_longest_path(self, weights: list[float] | None = None) -> list[NodeIdT]:
        """Return the longest path in the DAG as a list of node IDs."""
        self._require_directed("dag_longest_path")
        return _dag_longest_path_ctx(self._graph._graph_capsule, weights, *self._masks())

    def bfs(self, source: NodeIdT) -> list[NodeIdT]:
        """Return nodes visited in BFS order from source. An unknown or excluded source raises ``ValueError``."""
        return _bfs_ctx(self._graph._graph_capsule, source, *self._masks())

    def shortest_path(
        self,
        weights: list[float],
        source: NodeIdT,
        target: NodeIdT,
    ) -> list[NodeIdT]:
        """Return the shortest weighted path from source to target.

        Runs a bidirectional Dijkstra, so only a small part of a large graph is
        settled. One weight per edge, or one per terminal once an edge has more
        than two terminals; an edge then costs its entry terminal's weight plus its
        exit terminal's weight. Pass ``weights`` as a float64 buffer (a numpy
        ``float64`` array or ``array.array("d", ...)``) to hand it to C as is; a
        list of floats is converted element by element first, which costs more
        than the search. Weights must be at least 0, a terminal weight as long as
        every pass costs at least 0: else, and on NaN, ``ValueError``. An edge at
        infinity is never passed. An unknown or excluded source raises
        ``ValueError``; an unknown or excluded target gives ``[]``.
        """
        _distance, path = _dijkstra_ctx(self._graph._graph_capsule, weights, source, target, *self._masks())
        return path

    def shortest_path_lengths(
        self,
        weights: list[float],
        source: NodeIdT,
        cutoff: float | None = None,
    ) -> dict[NodeIdT, float]:
        """Return {node_id: distance} for all nodes reachable from source.

        Weights and source as in ``shortest_path``.
        """
        cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
        return _shortest_path_lengths_ctx(
            self._graph._graph_capsule, weights, source, cutoff_or_unbounded, *self._masks()
        )

    def multi_source_shortest_path_lengths(
        self,
        weights: list[float],
        sources: Sequence[NodeIdT],
        cutoff: float | None = None,
    ) -> dict[NodeIdT, float]:
        """Return {node_id: distance} from nearest source to each reachable node.

        Weights and each source as in ``shortest_path``.
        """
        cutoff_or_unbounded = cutoff if cutoff is not None else -1.0
        return _multi_source_dijkstra_ctx(
            self._graph._graph_capsule, weights, sources, cutoff_or_unbounded, *self._masks()
        )

    def eccentricity(self, weights: list[float], source: NodeIdT) -> float:
        """Return the eccentricity of source (max shortest-path distance).

        Weights and source as in ``shortest_path``.
        """
        lengths = self.shortest_path_lengths(weights, source)
        return max(lengths.values())

    def min_cost_flow(
        self,
        capacities: Sequence[int],
        costs: Sequence[int],
        supplies: Sequence[int],
    ) -> MinCostFlow | None:
        """Return the flow of least total cost under the masks, see ``Graph.min_cost_flow``.

        The sequences keep their full length, and the entries of excluded edges and nodes are
        ignored: the supplies of the remaining nodes must sum to 0. An excluded edge, an
        edge at an excluded node and an edge with an excluded terminal have flow 0.
        """
        self._require_directed("min_cost_flow")
        raw = _min_cost_flow_ctx(self._graph._graph_capsule, capacities, costs, supplies, *self._masks())
        return MinCostFlow.from_buffer(raw)


def for_each_edge_excluded(
    graph: Graph[NodeIdT, BranchIdT],
    algorithm: str,
    edge_indices: Iterable[int] | None = None,
    **algorithm_kwargs: object,
) -> Iterator[tuple[EdgeIndex, object]]:
    """Run an algorithm once per excluded edge, yielding (edge_index, result).

    Reuses a single mask bytearray, toggling one bit per iteration.
    If edge_indices is None, iterates over all edges.
    """
    excluded_edges = bytearray(graph.edge_count)
    indices = edge_indices if edge_indices is not None else range(graph.edge_count)
    for idx in indices:
        _require_edge_index(idx, graph.edge_count)
        excluded_edges[idx] = 1
        view = GraphView._from_excluded_edges(graph, excluded_edges)
        result = getattr(view, algorithm)(**algorithm_kwargs)
        if isinstance(result, types.GeneratorType):
            result = list(result)
        yield EdgeIndex(idx), result
        excluded_edges[idx] = 0


# ── DAG structure learning ──


def hill_climb_k2(
    data: list[list[int]],
    cardinalities: list[int],
    *,
    max_indegree: int = 1,
    tabu_length: int = 100,
    epsilon: float = 1e-4,
    max_iter: int = 1_000_000,
) -> list[tuple[int, int]]:
    """Learn DAG structure via greedy hill-climb with K2 scoring.

    Finds the directed acyclic graph that best explains the data according
    to the K2 Bayesian scoring function, using a greedy search over single-edge
    add/remove/flip operations.

    Args:
        data: Dataset as list of rows. Each row is a list of int values
              in range ``[0, cardinality)``. Shape: ``(n_samples, n_vars)``.
        cardinalities: Number of possible values per variable.
        max_indegree: Maximum number of parents per node. Default 1.
        tabu_length: Number of recent operations to forbid (prevents cycling).
        epsilon: Minimum score improvement to continue searching.
        max_iter: Maximum number of hill-climb iterations.

    Returns:
        List of ``(parent, child)`` edge tuples representing the learned DAG.
    """
    return _hill_climb_k2(
        data,
        cardinalities,
        max_indegree,
        tabu_length,
        epsilon,
        max_iter,
    )


def estimate_cpds(
    data: list[list[int]],
    cardinalities: list[int],
    edges: list[tuple[int, int]],
) -> dict[int, list[list[float]]]:
    """Estimate CPDs for all variables given DAG edges and data.

    Uses Laplace (add-1) smoothing. Each CPD is a list of probability
    distributions, one per parent configuration. Each distribution sums to 1.0.

    Args:
        data: Dataset as list of rows (n_samples x n_vars).
        cardinalities: Number of possible values per variable.
        edges: List of (parent, child) edge tuples from the learned DAG.

    Returns:
        Dict mapping variable index to its CPD:
        ``{var: [[p(var=0|pa_config), p(var=1|pa_config), ...] for each pa_config]}``
    """
    return _estimate_cpds(data, cardinalities, edges)


def k2_local_score(
    data: list[list[int]],
    cardinalities: list[int],
    child: int,
    parents: list[int],
) -> float:
    """Compute K2 local score for a variable given its parents.

    Args:
        data: Dataset as list of rows (n_samples x n_vars).
        cardinalities: Number of possible values per variable.
        child: Index of the target variable.
        parents: List of parent variable indices.

    Returns:
        K2 score (higher is better).
    """
    return _k2_local_score(data, cardinalities, child, parents)
