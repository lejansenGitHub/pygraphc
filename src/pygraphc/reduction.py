"""Node-preserving graph reduction kernel (Python tier).

The partition step and the edge split of the quotient run in the C tier on
int32 label arrays of ``pygraphc.Graph`` (``component_labels`` and
``quotient_edges`` under an edge mask). Everything above them lives here:
quotient with edge identity, lift with a fixed combination order, the fixpoint
reduction with series-parallel provenance, the tree folds and scenario
application.

Node ids are non-negative integers because the C tier interns them. Edge ids
are opaque hashable values and every edge keeps its identity through every
operation. Every operation is deterministic: ties are broken by id order,
never by hash order. Self-loops take part in no move and leave with their node.

The module depends on ``pygraphc`` only for ``pygraphc.Graph`` and its views;
the package is imported as a module so that ``pygraphc/__init__.py`` can
re-export the kernel without a circular import.
"""

from __future__ import annotations

import heapq
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import cached_property
from itertools import count, product
from types import MappingProxyType
from typing import Generic, Literal, TypeAlias, TypeVar, cast

import pygraphc

__all__ = [
    "EdgeId",
    "Leaf",
    "MultiGraph",
    "Parallel",
    "Partition",
    "Payload",
    "PendantAction",
    "PendantPolicy",
    "Reduced",
    "SPTree",
    "Series",
    "SeriesStep",
    "TreeKind",
    "TreeRecord",
    "VirtualEdgeId",
    "closed",
    "leaves",
    "lift",
    "minimal_toggles",
    "paths",
    "quotient",
    "reduce",
    "scenario",
    "series_chain",
    "tree_from_records",
    "tree_records",
]

EdgeId = TypeVar("EdgeId", bound=Hashable)
Payload = TypeVar("Payload")


def _order_key(value: object) -> tuple[int, str, int | str]:
    """Total order over opaque ids of mixed types.

    Integers order numerically and come first, so a block id is the
    numerically smallest member. Everything else orders by type name, then by
    ``repr``. Virtual edge ids come after every input edge id, in creation order.
    """
    if isinstance(value, VirtualEdgeId):
        return (2, "", value.index)
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, "", value)
    return (1, type(value).__name__, repr(value))


def _check_node_ids(node_ids: Iterable[int]) -> None:
    """Node ids must be non-negative ints (``bool`` excluded) so the C tier can intern them.

    A wrong type raises ``TypeError``, a negative id ``ValueError``.
    """
    for node_id in node_ids:
        if isinstance(node_id, bool) or not isinstance(node_id, int):
            message = f"node ids must be ints, got {node_id!r}"
            raise TypeError(message)
        if node_id < 0:
            message = f"node ids must be non-negative, got {node_id}"
            raise ValueError(message)


def _sorted_pair(first_node: int, second_node: int) -> tuple[int, int]:
    return (first_node, second_node) if first_node <= second_node else (second_node, first_node)


# ---------------------------------------------------------------------------
# Multigraph with edge identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VirtualEdgeId:
    """Id of an edge produced by a series or parallel move, numbered in creation order.

    A reduction whose input already contains virtual ids (the residual of an
    earlier reduction) numbers its own edges above the largest one present, so
    generated ids never collide with input ids.
    """

    index: int


@dataclass(frozen=True)
class MultiGraph(Generic[EdgeId]):
    """Multigraph whose edges are identified by id, never by endpoint pair.

    Treated as an immutable value: the masked C graph used for partitions
    is built once per instance and reused by every scenario. Node ids are
    validated at construction (``TypeError`` for a non-int, ``ValueError``
    otherwise); ``nodes`` is stored as a list whatever sequence was given.
    """

    nodes: list[int]
    endpoints: dict[EdgeId, tuple[int, int]]

    def __post_init__(self) -> None:
        nodes = list(self.nodes)
        object.__setattr__(self, "nodes", nodes)
        _check_node_ids(nodes)
        node_set = set(nodes)
        if len(node_set) != len(nodes):
            duplicates = sorted(node_id for node_id, occurrences in Counter(nodes).items() if occurrences > 1)
            message = f"node ids must be unique, duplicates: {duplicates}"
            raise ValueError(message)
        for edge_id, (from_node, to_node) in self.endpoints.items():
            if from_node not in node_set or to_node not in node_set:
                message = f"edge {edge_id!r} has an endpoint that is not a node: {(from_node, to_node)}"
                raise ValueError(message)

    @cached_property
    def _kernel(self) -> _KernelGraph[EdgeId]:
        nodes = sorted(self.nodes)
        edge_ids = sorted(self.endpoints, key=_order_key)
        kernel_graph = pygraphc.Graph(nodes, [self.endpoints[edge_id] for edge_id in edge_ids])
        return _KernelGraph(nodes, edge_ids, kernel_graph)


@dataclass(frozen=True)
class _KernelGraph(Generic[EdgeId]):
    """Parsed C graph of a multigraph with the node id at every node index and the edge id at every edge index.

    Node ids are in increasing order, so the smallest node index of a block is
    its smallest member and a C label becomes the block id by one list lookup.
    Edge ids are in ``_order_key`` order, so edge index order is edge id order.
    """

    nodes: list[int]
    edge_ids: list[EdgeId]
    graph: pygraphc.Graph[int, int]

    def restricted_to(self, kept: AbstractSet[EdgeId]) -> pygraphc.GraphView[int, int]:
        """View that masks every edge outside ``kept``; the parsed graph is never rebuilt."""
        return self.graph.without_edges([index for index, edge_id in enumerate(self.edge_ids) if edge_id not in kept])


# ---------------------------------------------------------------------------
# Partition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Partition:
    """Node to block mapping with constant-time lookup through ``block_of``.

    Block ids are the minimum member id, so they are content addressed and
    reproducible regardless of input order.
    """

    block_of: dict[int, int]

    @classmethod
    def from_components(cls, graph: MultiGraph[EdgeId], active: AbstractSet[EdgeId]) -> Partition:
        """Connected components of the graph restricted to the active edges.

        The inactive edges are a byte mask on the cached C graph, so applying
        a different active set never rebuilds the graph. The C tier returns
        one int32 label per node, the node index of the block's smallest
        member, so no set per block is ever built.
        """
        kernel = graph._kernel
        labels = kernel.restricted_to(active).component_labels()
        nodes = kernel.nodes
        return cls({node_id: nodes[label] for node_id, label in zip(nodes, labels, strict=True)})

    @classmethod
    def from_groups(cls, groups: Iterable[Iterable[int]]) -> Partition:
        """Explicit grouping, for callers that already know the blocks."""
        block_of: dict[int, int] = {}
        for group in groups:
            members = list(group)
            _check_node_ids(members)
            representative = min(members)
            for node_id in members:
                block_of[node_id] = representative
        return cls(block_of)

    def blocks(self) -> dict[int, list[int]]:
        """Members per block, blocks and members in increasing id order."""
        members: dict[int, list[int]] = {}
        for node_id in sorted(self.block_of):
            members.setdefault(self.block_of[node_id], []).append(node_id)
        return dict(sorted(members.items()))

    def compose(self, finer: Partition) -> Partition:
        """Partition of the original nodes when self partitions the blocks of the finer partition."""
        return Partition({node_id: self.block_of[block_id] for node_id, block_id in finer.block_of.items()})

    def refines(self, coarser: Partition) -> bool:
        """Every block of self lies inside one block of the coarser partition."""
        image: dict[int, int] = {}
        for node_id, block_id in self.block_of.items():
            target = coarser.block_of[node_id]
            if image.setdefault(block_id, target) != target:
                return False
        return True


def quotient(
    partition: Partition,
    graph: MultiGraph[EdgeId],
    crossing: AbstractSet[EdgeId],
) -> tuple[MultiGraph[EdgeId], dict[int, list[EdgeId]]]:
    """Meta multigraph over the blocks in which every crossing edge keeps its identity.

    Crossing edges with both endpoints in one block are returned separately
    as the internal edges of that block. The C tier splits the edges in one
    pass over an int32 label per node (the position of the node's block in
    the sorted block list); the meta edges come back in edge id order. The
    partition must name a block for every node of the graph.
    """
    block_ids = sorted(set(partition.block_of.values()))
    label_by_block_id = {block_id: index for index, block_id in enumerate(block_ids)}
    kernel = graph._kernel
    labels = memoryview(array("i", [label_by_block_id[partition.block_of[node_id]] for node_id in kernel.nodes]))
    from_labels, to_labels, crossing_indices, internal_indices = kernel.restricted_to(crossing).quotient_edges(labels)
    endpoints: dict[EdgeId, tuple[int, int]] = {
        kernel.edge_ids[index]: (block_ids[from_label], block_ids[to_label])
        for from_label, to_label, index in zip(from_labels, to_labels, crossing_indices, strict=True)
    }
    internal: dict[int, list[EdgeId]] = {}
    for index in internal_indices:
        edge_id = kernel.edge_ids[index]
        internal.setdefault(partition.block_of[graph.endpoints[edge_id][0]], []).append(edge_id)
    return MultiGraph(block_ids, endpoints), internal


def lift(
    partition: Partition,
    attribute: Mapping[int, Payload],
    combine: Callable[[Payload, Payload], Payload],
) -> dict[int, Payload]:
    """Combine node attributes per block in increasing node order."""
    lifted: dict[int, Payload] = {}
    for node_id in sorted(attribute):
        block_id = partition.block_of[node_id]
        value = attribute[node_id]
        lifted[block_id] = value if block_id not in lifted else combine(lifted[block_id], value)
    return lifted


# ---------------------------------------------------------------------------
# Series-parallel provenance tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Leaf(Generic[EdgeId]):
    """An edge of the input graph.

    Equality and hashing are the generated ones over the edge id. A leaf has
    no children, so neither can recurse and there is nothing to cache: the
    interior tree nodes below cache their hash because a structural one would walk
    their subtree. One leaf exists per edge of the input, so this constructor
    is the busiest in the module and stays as thin as the dataclass allows.
    """

    edge_id: EdgeId


@dataclass(frozen=True, eq=False, repr=False)
class Series(Generic[EdgeId]):
    """Children ordered from the from-endpoint to the to-endpoint of the merged edge.

    ``interior_nodes`` records the eliminated node so node payloads can be
    folded; the material folded into it beforehand is in
    ``Reduced.folded_interior``.

    Equality is identity. ``reduce`` creates every interior tree node once, in
    the move that produces it, and the leaf sets of distinct live edges are
    disjoint, so two structurally equal nodes never coexist and a recursive
    structural comparison would only fail on deep chains. The hash is computed
    once from the children's cached hashes, so hashing and ``frozenset``
    membership are constant-time and recursion-free as well. Compare structures
    through ``tree_records``.
    """

    children: tuple[SPTree[EdgeId], ...]
    interior_nodes: tuple[int, ...]
    _hash: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((Series, self.children, self.interior_nodes)))

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"Series(children={len(self.children)}, leaves={len(leaves(self))})"


@dataclass(frozen=True, eq=False, repr=False)
class Parallel(Generic[EdgeId]):
    """Unordered children between the same endpoint pair. Equality is identity, see ``Series``."""

    children: frozenset[SPTree[EdgeId]]
    _hash: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((Parallel, self.children)))

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"Parallel(children={len(self.children)}, leaves={len(leaves(self))})"


SPTree: TypeAlias = Leaf[EdgeId] | Series[EdgeId] | Parallel[EdgeId]

TreeKind: TypeAlias = Literal["leaf", "series", "parallel"]
TreeRecord: TypeAlias = tuple[int, TreeKind, tuple[int, ...], tuple[int, ...], EdgeId | None]


def _children(node: Series[EdgeId] | Parallel[EdgeId]) -> Iterable[SPTree[EdgeId]]:
    return node.children


def _post_order(
    tree: SPTree[EdgeId],
    children_of: Callable[[Series[EdgeId] | Parallel[EdgeId]], Iterable[SPTree[EdgeId]]] = _children,
) -> list[SPTree[EdgeId]]:
    """Every node of the tree once, children before parents in the order ``children_of`` gives, without recursion."""
    order: list[SPTree[EdgeId]] = []
    visited: set[int] = set()
    stack: list[tuple[SPTree[EdgeId], bool]] = [(tree, False)]
    while stack:
        node, children_done = stack.pop()
        if id(node) in visited:
            continue
        if children_done or isinstance(node, Leaf):
            visited.add(id(node))
            order.append(node)
            continue
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(list(children_of(node))))
    return order


def _canonical_post_order(tree: SPTree[EdgeId]) -> list[SPTree[EdgeId]]:
    """Post-order with parallel children in increasing order of their smallest leaf id.

    Series children keep their order. Nothing depends on hash order, so the
    result is the same in every process. Parallel children of a tree produced
    by ``reduce`` have disjoint leaf sets, so their smallest leaves differ.
    """
    smallest_leaf_key_by_tree_node: dict[int, tuple[int, str, int | str]] = {}
    for node in _post_order(tree):
        if isinstance(node, Leaf):
            smallest_leaf_key_by_tree_node[id(node)] = _order_key(node.edge_id)
        else:
            smallest_leaf_key_by_tree_node[id(node)] = min(
                smallest_leaf_key_by_tree_node[id(child)] for child in node.children
            )

    def ordered_children(node: Series[EdgeId] | Parallel[EdgeId]) -> Iterable[SPTree[EdgeId]]:
        if isinstance(node, Series):
            return node.children
        return sorted(node.children, key=lambda child: smallest_leaf_key_by_tree_node[id(child)])

    return _post_order(tree, ordered_children)


def tree_records(tree: SPTree[EdgeId]) -> list[TreeRecord[EdgeId]]:
    """Post-order operation log of the tree: one ``(index, kind, child indices, interior nodes, leaf id)`` per node.

    Children come before parents, the last record is the root, parallel
    children are listed by their smallest leaf id and never in hash order. The
    log is built without recursion and is the canonical serialisable form of a
    tree: two trees are structurally equal exactly when their logs are equal.
    ``tree_from_records`` inverts it.
    """
    order = _canonical_post_order(tree)
    record_index_by_tree_node = {id(node): index for index, node in enumerate(order)}
    records: list[TreeRecord[EdgeId]] = []
    for index, node in enumerate(order):
        if isinstance(node, Leaf):
            records.append((index, "leaf", (), (), node.edge_id))
        elif isinstance(node, Series):
            child_indices = tuple(record_index_by_tree_node[id(child)] for child in node.children)
            records.append((index, "series", child_indices, node.interior_nodes, None))
        else:
            child_indices = tuple(sorted(record_index_by_tree_node[id(child)] for child in node.children))
            records.append((index, "parallel", child_indices, (), None))
    return records


def tree_from_records(records: Sequence[TreeRecord[EdgeId]]) -> SPTree[EdgeId]:
    """Rebuild a tree from its ``tree_records`` log without recursion; the last record is the root."""
    nodes: list[SPTree[EdgeId]] = []
    for index, kind, child_indices, interior_nodes, edge_id in records:
        if index != len(nodes):
            message = f"record index {index} out of order, expected {len(nodes)}"
            raise ValueError(message)
        if kind == "leaf":
            nodes.append(Leaf(cast("EdgeId", edge_id)))
        elif kind == "series":
            nodes.append(Series(tuple(nodes[child] for child in child_indices), interior_nodes))
        else:
            nodes.append(Parallel(frozenset(nodes[child] for child in child_indices)))
    if not nodes:
        message = "a tree has at least one record"
        raise ValueError(message)
    return nodes[-1]


def leaves(tree: SPTree[EdgeId]) -> frozenset[EdgeId]:
    """Edge ids of the input graph represented by the tree."""
    return frozenset(node.edge_id for node in _post_order(tree) if isinstance(node, Leaf))


def paths(tree: SPTree[EdgeId], cutoff: int | None = None) -> set[frozenset[EdgeId]]:
    """Edge sets of all simple paths represented by the tree.

    Series is the product of the children, parallel the union. The cutoff
    prunes inside every product, never afterwards.
    """
    order = _post_order(tree)
    pending_parents = Counter(id(child) for node in order if not isinstance(node, Leaf) for child in node.children)
    paths_by_tree_node: dict[int, set[frozenset[EdgeId]]] = {}
    for node in order:
        if isinstance(node, Leaf):
            paths_by_tree_node[id(node)] = {frozenset({node.edge_id})}
            continue
        child_paths = [_release(paths_by_tree_node, pending_parents, id(child)) for child in node.children]
        if isinstance(node, Parallel):
            paths_by_tree_node[id(node)] = set().union(*child_paths)
            continue
        result: set[frozenset[EdgeId]] = set()
        for combination in product(*child_paths):
            joined: frozenset[EdgeId] = frozenset().union(*combination)
            if cutoff is None or len(joined) <= cutoff:
                result.add(joined)
        paths_by_tree_node[id(node)] = result
    return paths_by_tree_node[id(tree)]


def _release(
    paths_by_tree_node: dict[int, set[frozenset[EdgeId]]],
    pending_parents: Counter[int],
    child_key: int,
) -> set[frozenset[EdgeId]]:
    """Path set of a child, dropped from the table once its last parent has consumed it."""
    pending_parents[child_key] -= 1
    if pending_parents[child_key] == 0:
        return paths_by_tree_node.pop(child_key)
    return paths_by_tree_node[child_key]


def _closed_states(tree: SPTree[EdgeId], edge_closed: Mapping[EdgeId, bool]) -> dict[int, bool]:
    """Closed state of every tree node, keyed by ``id``. Series is AND, parallel is OR."""
    closed_by_tree_node: dict[int, bool] = {}
    for node in _post_order(tree):
        if isinstance(node, Leaf):
            closed_by_tree_node[id(node)] = edge_closed[node.edge_id]
        elif isinstance(node, Series):
            closed_by_tree_node[id(node)] = all(closed_by_tree_node[id(child)] for child in node.children)
        else:
            closed_by_tree_node[id(node)] = any(closed_by_tree_node[id(child)] for child in node.children)
    return closed_by_tree_node


def closed(tree: SPTree[EdgeId], edge_closed: Mapping[EdgeId, bool]) -> bool:
    """Boolean state fold. Series is AND, parallel is OR."""
    return _closed_states(tree, edge_closed)[id(tree)]


def _toggle_order(toggle_set: frozenset[EdgeId]) -> tuple[int, list[tuple[int, str, int | str]]]:
    """Tie-break key of a candidate toggle set: fewer leaves first, then leaf id order."""
    return (len(toggle_set), sorted(map(_order_key, toggle_set)))


def minimal_toggles(
    tree: SPTree[EdgeId],
    edge_closed: Mapping[EdgeId, bool],
    *,
    target_closed: bool,
    togglable_leaves: AbstractSet[EdgeId] | None = None,
) -> frozenset[EdgeId] | None:
    """Smallest set of togglable leaves whose toggling makes the tree take the target state.

    Series to closed needs every child closed, series to open needs one child
    open and takes the cheapest. Parallel is the dual. Ties are broken by
    edge id order.

    ``togglable_leaves`` are the leaves that may be flipped; by default every
    leaf may, which is the behaviour of the fold without it. A leaf outside the
    set keeps the state ``edge_closed`` gives it, so a series node that must
    become closed is unreachable as soon as one child is, while a series node
    that must become open picks the cheapest among the reachable children only.
    Parallel is the dual.

    An empty set and ``None`` are different answers. The empty set means the
    tree already takes the target state and nothing has to be toggled. ``None``
    means no subset of ``togglable_leaves`` makes the tree take the target
    state.
    """
    closed_by_tree_node = _closed_states(tree, edge_closed)
    toggles_by_tree_node: dict[int, frozenset[EdgeId] | None] = {}
    for node in _post_order(tree):
        if closed_by_tree_node[id(node)] == target_closed:
            toggles_by_tree_node[id(node)] = frozenset()
        elif isinstance(node, Leaf):
            togglable = togglable_leaves is None or node.edge_id in togglable_leaves
            toggles_by_tree_node[id(node)] = frozenset({node.edge_id}) if togglable else None
        elif isinstance(node, Series) == target_closed:
            options = [toggles_by_tree_node[id(child)] for child in node.children]
            reachable = [option for option in options if option is not None]
            toggles_by_tree_node[id(node)] = (
                frozenset[EdgeId]().union(*reachable) if len(reachable) == len(options) else None
            )
        else:
            candidates = [toggles_by_tree_node[id(child)] for child in node.children]
            reachable = [candidate for candidate in candidates if candidate is not None]
            toggles_by_tree_node[id(node)] = min(reachable, key=_toggle_order) if reachable else None
    return toggles_by_tree_node[id(tree)]


@dataclass(frozen=True)
class SeriesStep(Generic[EdgeId]):
    """One position along a series chain: the node stepped from, the subtree crossed, the node reached."""

    from_node: int
    subtree: SPTree[EdgeId]
    to_node: int


def _has_chain_order(tree: SPTree[EdgeId]) -> bool:
    """A leaf and a series node run along a chain; the children of a parallel node are alternatives."""
    return not isinstance(tree, Parallel)


def _check_interior_count(node: Series[EdgeId]) -> None:
    """A series node has exactly one eliminated node between each pair of neighboring children."""
    if len(node.interior_nodes) != len(node.children) - 1:
        message = (
            f"a series node with {len(node.children)} children needs {len(node.children) - 1} "
            f"interior nodes, got {len(node.interior_nodes)}"
        )
        raise ValueError(message)


def _chain_boundaries(
    tree: SPTree[EdgeId],
    edge_endpoints: Mapping[EdgeId, tuple[int, int]],
) -> dict[int, frozenset[int]]:
    """The two nodes every subtree spans, by node identity.

    A leaf spans the endpoints of its edge. A parallel node spans what its
    children span, which is the same pair for all of them. A series node spans
    what its children span except the nodes its merges ate, which are exactly
    its interior nodes. Anything else is not a piece of a chain and is an error.

    Walks the whole subtree and returns nothing to reuse, which is what makes a
    descent with ``series_chain`` quadratic, see there.
    """
    boundaries_by_tree_node: dict[int, frozenset[int]] = {}
    for node in _post_order(tree):
        if isinstance(node, Leaf):
            if node.edge_id not in edge_endpoints:
                message = f"leaf edge {node.edge_id!r} is not an edge of the graph the endpoints come from"
                raise ValueError(message)
            spanned = frozenset(edge_endpoints[node.edge_id])
        else:
            spanned = frozenset[int]().union(*(boundaries_by_tree_node[id(child)] for child in node.children))
            if isinstance(node, Series):
                _check_interior_count(node)
                spanned -= frozenset(node.interior_nodes)
        if len(spanned) != 2:
            message = f"{node!r} spans {sorted(spanned)}, a subtree of a chain spans exactly two nodes"
            raise ValueError(message)
        boundaries_by_tree_node[id(node)] = spanned
    return boundaries_by_tree_node


def _in_walk_order(
    node: Series[EdgeId],
    step_from: int,
    boundaries_by_tree_node: Mapping[int, frozenset[int]],
) -> tuple[tuple[SPTree[EdgeId], ...], tuple[int, ...]]:
    """The children and interior nodes of a series node in the direction that leaves ``step_from``.

    The stored order runs between the two nodes the series node spans, and its
    first child touches one of them. The walk crosses the node in stored order
    when that node is the one it steps from and against it otherwise, which is
    unambiguous because an interior node is never an endpoint.
    """
    if step_from in boundaries_by_tree_node[id(node.children[0])]:
        return node.children, node.interior_nodes
    if step_from in boundaries_by_tree_node[id(node.children[-1])]:
        return tuple(reversed(node.children)), tuple(reversed(node.interior_nodes))
    message = f"node {step_from} is an endpoint of no outer child of {node!r}, so the chain does not run through it"
    raise ValueError(message)


def series_chain(
    tree: SPTree[EdgeId],
    edge_endpoints: Mapping[EdgeId, tuple[int, int]],
    start_node: int,
) -> list[SeriesStep[EdgeId]]:
    """Ordered steps along a series chain, walked from ``start_node``, one step per position.

    ``edge_endpoints`` is the endpoint mapping of the graph the tree was
    reduced from, which is ``MultiGraph.endpoints`` of that graph; every leaf of
    the tree is one of its edges. The nodes a subtree spans follow from it, and
    with them the direction each child runs, which the tree itself does not
    record: the stored order of a series node is the direction of the merge that
    created it and a later merge can cross it either way. A ``Leaf`` is a chain
    of one step.

    A series node nested in a series node is a sub-chain and is flattened into
    the sequence, so index ``i`` addresses the ``i``-th subtree along the whole
    chain and the length is the number of positions on it. A ``Parallel`` child
    is one position: its children carry no order, so the step names the whole
    parallel subtree.

    Walking from the other endpoint returns the reversed sequence with every
    step reversed, so the two walks of a chain are mutual reverses.

    Raises ``ValueError`` for a ``Parallel`` tree, whose children have no order,
    for a start node that is not an endpoint of the tree, for a leaf that is not
    an edge of the graph, for a subtree that does not span exactly two nodes,
    for a series node whose interior nodes do not number one fewer than its
    children, which leaves the chain ambiguous, for a series node the walk
    reaches at a node neither of its outer children touches, and for a subtree
    whose spanned pair is not the pair of chain nodes its position sits
    between, which is a tree whose subtrees do not meet end to end.

    One call is linear in the size of ``tree``, nested parallel subtrees
    included: ``_chain_boundaries`` visits all of them, though only one chain
    is returned. **Known quadratic:** expanding a nested tree with one call per
    chain is therefore quadratic in its depth. Example: a ladder, a path
    1 - 2 - ... - n with an edge from every node to 0, reduced with 0 and 1
    preserved, nests n - 2 chains; 1000 nodes take 1.2 s, 2000 take 5.1 s.
    ``test_series_chain_descent_is_quadratic_on_a_ladder`` proves it.
    """
    if not _has_chain_order(tree):
        message = "a parallel tree has no chain order: its children are unordered alternatives, not a sequence"
        raise ValueError(message)
    boundaries_by_tree_node = _chain_boundaries(tree, edge_endpoints)
    spanned = boundaries_by_tree_node[id(tree)]
    if start_node not in spanned:
        endpoint_names = " and ".join(str(node_id) for node_id in sorted(spanned))
        message = f"start node {start_node} is not an endpoint of the tree, the endpoints are {endpoint_names}"
        raise ValueError(message)
    (end_node,) = spanned - {start_node}
    steps: list[SeriesStep[EdgeId]] = []
    pending: list[tuple[SPTree[EdgeId], int, int]] = [(tree, start_node, end_node)]
    while pending:
        subtree, step_from, step_to = pending.pop()
        subtree_span = boundaries_by_tree_node[id(subtree)]
        if subtree_span != frozenset({step_from, step_to}):
            message = (
                f"{subtree!r} spans {sorted(subtree_span)} but sits between {step_from} and {step_to} "
                f"on the chain, so the tree does not describe one"
            )
            raise ValueError(message)
        if not isinstance(subtree, Series):
            steps.append(SeriesStep(step_from, subtree, step_to))
            continue
        children, interior_nodes = _in_walk_order(subtree, step_from, boundaries_by_tree_node)
        chain_nodes = [step_from, *interior_nodes, step_to]
        pending.extend(
            (child, chain_nodes[position], chain_nodes[position + 1])
            for position, child in reversed(list(enumerate(children)))
        )
    return steps


def _interior_nodes(tree: SPTree[EdgeId]) -> list[int]:
    """Every node eliminated into the tree by a series move, in increasing id."""
    return sorted(node_id for node in _post_order(tree) if isinstance(node, Series) for node_id in node.interior_nodes)


# ---------------------------------------------------------------------------
# Node-preserving reduction
# ---------------------------------------------------------------------------


PendantAction: TypeAlias = Literal["absorb", "discard", "keep"]

_PENDANT_ACTIONS: frozenset[str] = frozenset({"absorb", "discard", "keep"})


@dataclass(frozen=True)
class PendantPolicy:
    """What the pendant move does at a node: absorb its material, discard it, or leave the node alone.

    ``absorb`` removes the pendant and hands its material to the neighbor,
    ``discard`` removes it and drops the material, ``keep`` makes the node
    ineligible for the pendant move so it survives with its one incidence. The
    action of a pendant move is the action of the node it removes, so material
    absorbed into a node earlier is discarded with it if that node discards.

    A default plus exceptions, not a mapping over every node: the decision is
    uniform for most of a graph and a caller reducing 20 000 nodes should name
    the handful that differ, not build a dict of 20 000 entries. An exception
    for a node that never becomes a pendant is harmless.

    The exceptions given are copied into a read-only mapping, so a policy is
    hashable and stays what it was validated as; without the copy a caller
    could add an unknown action afterwards and have it behave as ``discard``.
    """

    default: PendantAction = "absorb"
    exceptions: Mapping[int, PendantAction] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_node_ids(self.exceptions.keys())
        for action in (self.default, *self.exceptions.values()):
            if action not in _PENDANT_ACTIONS:
                message = f"pendant action must be one of {sorted(_PENDANT_ACTIONS)}, got {action!r}"
                raise ValueError(message)
        object.__setattr__(self, "exceptions", MappingProxyType(dict(self.exceptions)))

    def __hash__(self) -> int:
        """A mapping has no hash of its own, so the exceptions hash as their item set."""
        return hash((self.default, frozenset(self.exceptions.items())))

    def __reduce__(self) -> tuple[type[PendantPolicy], tuple[PendantAction, dict[int, PendantAction]]]:
        """Pickle and deep-copy through the constructor, since the read-only view itself is not picklable."""
        return (PendantPolicy, (self.default, dict(self.exceptions)))

    def action_at(self, node_id: int) -> PendantAction:
        """The action at one node, the default where no exception names it."""
        return self.exceptions.get(node_id, self.default)


@dataclass(frozen=True)
class Reduced(Generic[EdgeId]):
    """Residual multigraph, the provenance tree of every residual edge and the folded node material.

    ``folded_nodes`` holds, per surviving node, the pendant material folded
    into it. ``folded_interior`` holds, per node recorded in a series node of a
    residual tree, the material folded into it before its series move. Under a
    uniform ``absorb`` policy every eliminated node of a component with a
    preserved node appears exactly once: as a series interior node, in
    ``folded_nodes`` or in ``folded_interior``. A ``discard`` action drops the
    material of the pendant it removes, a ``keep`` action leaves the node in
    the residual and its ``folded_nodes`` entry with it.

    ``dropped`` lists, per pendant move in processing order, the neighbor the
    pendant hung on and the provenance tree of the removed edge, so edge
    material merged before its attachment became pendant (a ring returning to
    one node) stays available. Edges of components without a preserved node are not
    listed: no node absorbs them.
    """

    graph: MultiGraph[EdgeId | VirtualEdgeId]
    provenance: dict[EdgeId | VirtualEdgeId, SPTree[EdgeId]]
    folded_nodes: dict[int, list[int]]
    folded_interior: dict[int, list[int]]
    dropped: list[tuple[int, SPTree[EdgeId]]]


def _other_end(pair: tuple[int, int], node_id: int) -> int:
    from_node, to_node = pair
    return to_node if from_node == node_id else from_node


class _Reduction(Generic[EdgeId]):
    """Mutable state of one reduction run.

    Incidences are kept per node and the non-loop edges per endpoint pair, both
    updated by every move, so degrees and parallel candidates are read, never
    recomputed. Candidates wait in a min-heap keyed by processing rank and are
    re-validated when popped, which processes the first eligible node exactly
    like a full rescan would, at logarithmic cost per move.
    """

    def __init__(
        self,
        graph: MultiGraph[EdgeId],
        preserved_nodes: AbstractSet[int],
        protected: AbstractSet[int],
        *,
        pendant: PendantPolicy,
        series_ineligible: AbstractSet[int],
        order: Sequence[int] | None,
    ) -> None:
        self.graph = graph
        self.preserved_nodes = preserved_nodes
        self.protected = protected
        self.pendant = pendant
        self.series_ineligible = series_ineligible
        self.rank: dict[int, int] = {} if order is None else {node_id: rank for rank, node_id in enumerate(order)}
        self.unranked_rank = len(self.rank)
        self.endpoints: dict[EdgeId | VirtualEdgeId, tuple[int, int]] = {}
        self.provenance: dict[EdgeId | VirtualEdgeId, SPTree[EdgeId]] = {}
        self.incident: dict[int, set[EdgeId | VirtualEdgeId]] = {node_id: set() for node_id in graph.nodes}
        self.pair_edges: dict[tuple[int, int], set[EdgeId | VirtualEdgeId]] = {}
        self.loops: dict[int, list[EdgeId]] = {}
        self.folded_nodes: dict[int, list[int]] = {node_id: [] for node_id in graph.nodes}
        self.folded_interior: dict[int, list[int]] = {}
        self.dropped: list[tuple[int, SPTree[EdgeId]]] = []
        self.alive = set(graph.nodes)
        virtual_indices = (edge_id.index for edge_id in graph.endpoints if isinstance(edge_id, VirtualEdgeId))
        self.virtual_edge_indices = count(1 + max(virtual_indices, default=0))
        for edge_id in sorted(graph.endpoints, key=_order_key):
            from_node, to_node = graph.endpoints[edge_id]
            self.endpoints[edge_id] = (from_node, to_node)
            self.provenance[edge_id] = Leaf(edge_id)
            if from_node == to_node:
                self.loops.setdefault(from_node, []).append(edge_id)
            else:
                self._index_edge(edge_id, (from_node, to_node))

    def run(self) -> Reduced[EdgeId]:
        self._drop_components_without_preserved_nodes()
        self._merge_all_parallels()
        candidates = [self._priority(node_id) for node_id in self.alive if node_id not in self.preserved_nodes]
        heapq.heapify(candidates)
        while candidates:
            _rank, node_id = heapq.heappop(candidates)
            if node_id not in self.alive:
                continue
            for touched in self._move(node_id):
                if touched not in self.preserved_nodes:
                    heapq.heappush(candidates, self._priority(touched))
        residual: MultiGraph[EdgeId | VirtualEdgeId] = MultiGraph(sorted(self.alive), self.endpoints)
        return Reduced(residual, self.provenance, self.folded_nodes, self.folded_interior, self.dropped)

    def _priority(self, node_id: int) -> tuple[int, int]:
        """Heap key: the caller's rank if given (unlisted nodes last), then the node id."""
        return (self.rank.get(node_id, self.unranked_rank), node_id)

    def _drop_components_without_preserved_nodes(self) -> None:
        """A component without a preserved node carries no question and is removed whole."""
        components = Partition.from_components(self.graph, self.graph.endpoints.keys())
        preserved_blocks = {components.block_of[node_id] for node_id in self.preserved_nodes}
        for node_id in self.graph.nodes:
            if components.block_of[node_id] not in preserved_blocks:
                for edge_id in list(self.incident[node_id]):
                    self._remove_edge(edge_id)
                self.folded_nodes.pop(node_id)
                self._eliminate(node_id)

    def _move(self, node_id: int) -> tuple[int, ...]:
        """Apply the pendant or series move at the node if one applies; return the nodes whose incidences changed."""
        incident = self.incident[node_id]
        if len(incident) == 1:
            if self.pendant.action_at(node_id) == "keep":
                return ()
            (edge_id,) = incident
            return (self._pendant(node_id, edge_id),)
        if len(incident) == 2 and node_id not in self.protected and node_id not in self.series_ineligible:
            first, second = sorted(incident, key=_order_key)
            first_neighbor = _other_end(self.endpoints[first], node_id)
            second_neighbor = _other_end(self.endpoints[second], node_id)
            if first_neighbor != second_neighbor:
                return self._series(node_id, first, second, first_neighbor, second_neighbor)
        return ()

    def _pendant(self, node_id: int, edge_id: EdgeId | VirtualEdgeId) -> int:
        """Remove the pendant node and its edge; under ``absorb``, its material moves to the neighbor.

        The material is the node, what was folded into it, and every interior
        node of the removed edge's tree with what was folded into that. The
        tree itself is reported in ``dropped`` whatever the action.
        """
        neighbor = _other_end(self.endpoints[edge_id], node_id)
        tree = self.provenance[edge_id]
        interior = _interior_nodes(tree)
        self._remove_edge(edge_id)
        self.dropped.append((neighbor, tree))
        absorbed = [node_id, *self.folded_nodes.pop(node_id)]
        for interior_node in interior:
            absorbed.extend([interior_node, *self.folded_interior.pop(interior_node)])
        if self.pendant.action_at(node_id) == "absorb":
            self.folded_nodes[neighbor].extend(absorbed)
        self._eliminate(node_id)
        return neighbor

    def _series(
        self,
        node_id: int,
        first: EdgeId | VirtualEdgeId,
        second: EdgeId | VirtualEdgeId,
        first_neighbor: int,
        second_neighbor: int,
    ) -> tuple[int, int]:
        tree: SPTree[EdgeId] = Series((self.provenance[first], self.provenance[second]), (node_id,))
        self._remove_edge(first)
        self._remove_edge(second)
        self._add_edge(tree, (first_neighbor, second_neighbor))
        self.folded_interior[node_id] = self.folded_nodes.pop(node_id)
        self._eliminate(node_id)
        if first_neighbor not in self.protected and second_neighbor not in self.protected:
            parallel = self.pair_edges[_sorted_pair(first_neighbor, second_neighbor)]
            if len(parallel) >= 2:
                self._merge_parallel(first_neighbor, second_neighbor, sorted(parallel, key=_order_key))
        return first_neighbor, second_neighbor

    def _merge_all_parallels(self) -> None:
        """Initial parallel sweep, pairs in order of their first edge."""
        candidates = [
            (pair, sorted(edge_ids, key=_order_key))
            for pair, edge_ids in self.pair_edges.items()
            if len(edge_ids) >= 2 and pair[0] not in self.protected and pair[1] not in self.protected
        ]
        for (from_node, to_node), edge_ids in candidates:
            self._merge_parallel(from_node, to_node, edge_ids)

    def _merge_parallel(self, from_node: int, to_node: int, edge_ids: list[EdgeId | VirtualEdgeId]) -> None:
        tree: SPTree[EdgeId] = Parallel(frozenset(self.provenance[edge_id] for edge_id in edge_ids))
        for edge_id in edge_ids:
            self._remove_edge(edge_id)
        self._add_edge(tree, _sorted_pair(from_node, to_node))

    def _add_edge(self, tree: SPTree[EdgeId], pair: tuple[int, int]) -> None:
        edge_id = VirtualEdgeId(next(self.virtual_edge_indices))
        self.endpoints[edge_id] = pair
        self.provenance[edge_id] = tree
        self._index_edge(edge_id, pair)

    def _index_edge(self, edge_id: EdgeId | VirtualEdgeId, pair: tuple[int, int]) -> None:
        """Register a non-loop edge in the incidence sets and in the pair index."""
        from_node, to_node = pair
        self.incident[from_node].add(edge_id)
        self.incident[to_node].add(edge_id)
        self.pair_edges.setdefault(_sorted_pair(from_node, to_node), set()).add(edge_id)

    def _remove_edge(self, edge_id: EdgeId | VirtualEdgeId) -> None:
        """Unregister a non-loop edge; loops leave with their node in ``_eliminate``."""
        pair = self.endpoints.pop(edge_id)
        del self.provenance[edge_id]
        for node_id in pair:
            self.incident[node_id].discard(edge_id)
        key = _sorted_pair(*pair)
        pair_edge_ids = self.pair_edges[key]
        pair_edge_ids.discard(edge_id)
        if not pair_edge_ids:
            del self.pair_edges[key]

    def _eliminate(self, node_id: int) -> None:
        """Remove the node together with its self-loops."""
        for loop_id in self.loops.pop(node_id, []):
            del self.endpoints[loop_id]
            del self.provenance[loop_id]
        del self.incident[node_id]
        self.alive.discard(node_id)


def _reduce_python(
    graph: MultiGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
    order: Sequence[int] | None,
) -> Reduced[EdgeId]:
    """The worklist over candidate nodes, in Python. The reference semantics of ``reduce``."""
    return _Reduction(
        graph, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible, order=order
    ).run()


_OPERATION_LEAF = 0
_OPERATION_SERIES = 1
_OPERATION_PARALLEL = 2
_OPERATION_PENDANT = 3


def _node_masks(
    kernel: _KernelGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> tuple[bytearray, bytearray, bytearray, bytearray]:
    """The four per-node decisions as one byte per node index.

    Only the structural half of the pendant policy becomes a mask: whether a
    removed pendant's material is absorbed or discarded changes no move, so the
    fold reads that off the policy per removed node.
    """
    node_count = len(kernel.nodes)
    preserved_mask = bytearray(node_count)
    protected_mask = bytearray(node_count)
    series_blocked_mask = bytearray(node_count)
    keep_mask = bytearray(b"\x01" * node_count if pendant.default == "keep" else node_count)
    for node_id in preserved_nodes:
        preserved_mask[bisect_left(kernel.nodes, node_id)] = 1
    for node_id in protected:
        protected_mask[bisect_left(kernel.nodes, node_id)] = 1
    for node_id in series_ineligible:
        series_blocked_mask[bisect_left(kernel.nodes, node_id)] = 1
    for node_id, action in pendant.exceptions.items():
        keep_mask[bisect_left(kernel.nodes, node_id)] = 1 if action == "keep" else 0
    return preserved_mask, protected_mask, keep_mask, series_blocked_mask


def _structural_log_c(
    kernel: _KernelGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> pygraphc.ReductionLog:
    """The structural half of the ``"c"`` engine: one crossing for the whole fixpoint loop.

    C receives the cached compressed sparse row graph plus four byte masks over
    node indices and returns a flat operation log. It is a function of its own
    so that the structural work and the fold over its log can be called, and
    therefore measured, apart.

    Only the structural half of the pendant policy reaches C, as the keep mask:
    whether a removed pendant's material is absorbed or discarded changes no
    move, so the fold reads that off the policy per removed node.
    """
    preserved_mask, protected_mask, keep_mask, series_blocked_mask = _node_masks(
        kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible
    )
    return kernel.graph.series_parallel_reduce(
        preserved_mask, protected_mask, pendant_keep_mask=keep_mask, series_blocked_mask=series_blocked_mask
    )


def _reduce_c(
    graph: MultiGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> Reduced[EdgeId]:
    """The same reduction with the structural loop in C and the payload algebra folded here.

    The fold turns the operation log into the very ``Leaf``/``Series``/
    ``Parallel`` trees and the same bookkeeping the Python worklist builds.
    """
    kernel = graph._kernel
    log = _structural_log_c(kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible)
    return _fold_operation_log(graph, kernel, log, pendant=pendant)


def _sweep_parallels(state: pygraphc.ReductionState[int, int]) -> None:
    """Merge every parallel bundle of the whole state, which is the sweep that precedes any other move."""
    batch = state.batch_moves(_OPERATION_PARALLEL)
    if batch is not None:
        state.apply_batch(_OPERATION_PARALLEL, batch)


def _structural_log_moves(
    kernel: _KernelGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> pygraphc.ReductionLog:
    """The structural half of the ``"moves"`` engine: one C primitive per move.

    C keeps the half-edge incidence structure and the candidate queue behind
    an opaque handle, so nothing is rebuilt between moves; this loop asks for
    the next applicable move, applies it, and merges the parallel pair a
    series move reports. The moves therefore come in exactly the order the
    ``"c"`` engine applies them and the operation log is the same one.

    It is a function of its own so that the structural work and the fold
    over its log can be called, and therefore measured, apart.
    """
    preserved_mask, protected_mask, keep_mask, series_blocked_mask = _node_masks(
        kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible
    )
    with kernel.graph.series_parallel_state(
        preserved_mask, protected_mask, pendant_keep_mask=keep_mask, series_blocked_mask=series_blocked_mask
    ) as state:
        _sweep_parallels(state)
        next_move, apply_move = state.next_move, state.apply_move
        pair_edges, apply_parallel = state.pair_edges, state.apply_parallel
        move = next_move()
        while move is not None:
            _created, parallel_pending = apply_move(move)
            if parallel_pending:
                first_neighbor, second_neighbor = move[4], move[5]
                members = pair_edges(first_neighbor, second_neighbor)
                if members is not None:
                    apply_parallel(first_neighbor, second_neighbor, members)
            move = next_move()
        return state.log()


def _reduce_moves(
    graph: MultiGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> Reduced[EdgeId]:
    """The same reduction driven from Python over the C primitives, then the fold."""
    kernel = graph._kernel
    log = _structural_log_moves(
        kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible
    )
    return _fold_operation_log(graph, kernel, log, pendant=pendant)


def _structural_log_rounds(
    kernel: _KernelGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> pygraphc.ReductionLog:
    """The structural half of the ``"rounds"`` engine: one C primitive per kind per round.

    Each round asks for every currently applicable and mutually independent
    move of one kind and applies the whole batch, so the number of boundary
    crossings is proportional to the number of rounds rather than to the
    number of moves. A batch changes the order the merges happen in, so the
    provenance trees may differ in shape from the other engines' while
    describing the same thing; the residual, the leaves of every residual
    edge and the folded payloads are the same — except under a ``keep``
    pendant action, where the reduction is order-dependent by construction and
    a different order can leave a different set of nodes standing. Measured on
    300 random graphs under random policies: identical residuals without a
    ``keep`` action, seven differing with one.

    **Known quadratic:** every round searches all nodes for candidates
    (``batch_moves``), however few moves are left, so the cost is rounds times
    nodes. Example: on a ladder, a path 1 - 2 - ... - n with an edge from every
    node to 0, reduced with 0 and 1 preserved, only the far end can move, so n
    nodes take n - 1 rounds; at 4000 nodes the search is 99% of the structural
    time. The work queues of the other engines look only where the last move
    changed something and stay linear.
    ``test_rounds_engine_is_quadratic_on_a_ladder`` proves it.

    It is a function of its own so that the structural work and the fold
    over its log can be called, and therefore measured, apart.
    """
    preserved_mask, protected_mask, keep_mask, series_blocked_mask = _node_masks(
        kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible
    )
    with kernel.graph.series_parallel_state(
        preserved_mask, protected_mask, pendant_keep_mask=keep_mask, series_blocked_mask=series_blocked_mask
    ) as state:
        batch_moves, apply_batch = state.batch_moves, state.apply_batch
        progressed = True
        while progressed:
            progressed = False
            for kind in (_OPERATION_PENDANT, _OPERATION_SERIES, _OPERATION_PARALLEL):
                batch = batch_moves(kind)
                if batch is not None:
                    apply_batch(kind, batch)
                    progressed = True
        return state.log()


def _reduce_rounds(
    graph: MultiGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int],
    *,
    pendant: PendantPolicy,
    series_ineligible: AbstractSet[int],
) -> Reduced[EdgeId]:
    """The same reduction driven from Python over the C primitives, then the fold."""
    kernel = graph._kernel
    log = _structural_log_rounds(
        kernel, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible
    )
    return _fold_operation_log(graph, kernel, log, pendant=pendant)


def _fold_operation_log(
    graph: MultiGraph[EdgeId],
    kernel: _KernelGraph[EdgeId],
    log: pygraphc.ReductionLog,
    *,
    pendant: PendantPolicy,
) -> Reduced[EdgeId]:
    """Build the provenance trees and the folded node material from one pass over the log.

    Every leaf precedes every move, so the leaves are one comprehension and
    the loop runs over the moves only. Moves come in the order the worklist
    applies them, so replaying them reproduces ``folded_nodes``,
    ``folded_interior`` and ``dropped`` exactly, and the virtual edge ids
    handed to the series and parallel operations that produce an edge fall in
    the order the worklist creates them.

    A series operation carries the interior nodes of its subtree along, always
    extending the longer of the two child lists, so a pendant move reads them
    instead of walking its subtree and a chain of series moves stays linear.
    """
    nodes, edge_ids = kernel.nodes, kernel.edge_ids
    operation_kinds = log.op_kind.tolist()
    leaf_edge_indices = log.leaf_edge_index.tolist()
    leaf_count = operation_kinds.count(_OPERATION_LEAF)
    trees: dict[int, SPTree[EdgeId]] = {
        operation: Leaf(edge_ids[index]) for operation, index in enumerate(leaf_edge_indices[:leaf_count])
    }
    moves = zip(
        operation_kinds[leaf_count:],
        log.left[leaf_count:].tolist(),
        log.right[leaf_count:].tolist(),
        log.endpoint_u[leaf_count:].tolist(),
        log.interior_node[leaf_count:].tolist(),
        log.absorber[leaf_count:].tolist(),
        strict=True,
    )

    chain_children: dict[int, list[SPTree[EdgeId]]] = {}
    subtree_interior: dict[int, list[int]] = {}
    virtual_edge_id_by_operation: dict[int, VirtualEdgeId] = {}
    folded_nodes: dict[int, list[int]] = {}
    folded_interior: dict[int, list[int]] = {}
    dropped: list[tuple[int, SPTree[EdgeId]]] = []
    highest_edge_id = edge_ids[-1] if edge_ids else None
    virtual_ids = count(1 + (highest_edge_id.index if isinstance(highest_edge_id, VirtualEdgeId) else 0))

    for operation, (kind, left_operation, right_operation, first_endpoint, removed_node_index, absorber) in enumerate(
        moves, start=leaf_count
    ):
        if kind == _OPERATION_SERIES:
            interior_node = nodes[removed_node_index]
            trees[operation] = Series((trees[left_operation], trees[right_operation]), (interior_node,))
            carried = _joined(subtree_interior.pop(left_operation, None), subtree_interior.pop(right_operation, None))
            carried.append(interior_node)
            subtree_interior[operation] = carried
            folded_interior[interior_node] = folded_nodes.pop(interior_node, [])
            virtual_edge_id_by_operation[operation] = VirtualEdgeId(next(virtual_ids))
        elif kind == _OPERATION_PARALLEL:
            partial = chain_children.pop(left_operation, None)
            children = [trees[left_operation]] if partial is None else partial
            children.append(trees[right_operation])
            subtree_interior[operation] = _joined(
                subtree_interior.pop(left_operation, None), subtree_interior.pop(right_operation, None)
            )
            if first_endpoint < 0:
                chain_children[operation] = children
            else:
                trees[operation] = Parallel(frozenset(children))
                virtual_edge_id_by_operation[operation] = VirtualEdgeId(next(virtual_ids))
        else:
            tree = trees[left_operation]
            removed_node, neighbor = nodes[removed_node_index], nodes[absorber]
            dropped.append((neighbor, tree))
            absorbed = [removed_node, *folded_nodes.pop(removed_node, ())]
            for interior_node in sorted(subtree_interior.pop(left_operation, ())):
                absorbed.extend([interior_node, *folded_interior.pop(interior_node)])
            if pendant.action_at(removed_node) != "absorb":
                continue
            material = folded_nodes.get(neighbor)
            if material is None:
                folded_nodes[neighbor] = absorbed
            else:
                material.extend(absorbed)

    residual, provenance = _residual_from_log(
        kernel, log, trees, virtual_edge_id_by_operation, leaf_edge_indices, leaf_count
    )
    folded_nodes_by_survivor = {node_id: folded_nodes.pop(node_id, []) for node_id in residual.nodes}
    return Reduced(residual, provenance, folded_nodes_by_survivor, folded_interior, dropped)


def _residual_from_log(
    kernel: _KernelGraph[EdgeId],
    log: pygraphc.ReductionLog,
    trees: Mapping[int, SPTree[EdgeId]],
    virtual_edge_id_by_operation: Mapping[int, VirtualEdgeId],
    leaf_edge_indices: Sequence[int],
    leaf_count: int,
) -> tuple[MultiGraph[EdgeId | VirtualEdgeId], dict[EdgeId | VirtualEdgeId, SPTree[EdgeId]]]:
    """The surviving nodes and the endpoints and provenance tree of every surviving edge.

    Surviving edges come in slot order, which is the order the worklist leaves
    them in. An operation below ``leaf_count`` is a leaf and its edge keeps its
    input edge id; every other surviving edge is one a move produced.
    """
    nodes, edge_ids = kernel.nodes, kernel.edge_ids
    endpoints: dict[EdgeId | VirtualEdgeId, tuple[int, int]] = {}
    provenance: dict[EdgeId | VirtualEdgeId, SPTree[EdgeId]] = {}
    for operation, from_index, to_index in zip(
        log.residual_op.tolist(), log.residual_u.tolist(), log.residual_v.tolist(), strict=True
    ):
        edge_id: EdgeId | VirtualEdgeId = (
            edge_ids[leaf_edge_indices[operation]]
            if operation < leaf_count
            else virtual_edge_id_by_operation[operation]
        )
        endpoints[edge_id] = (nodes[from_index], nodes[to_index])
        provenance[edge_id] = trees[operation]
    surviving = [nodes[index] for index in log.surviving_nodes.tolist()]
    return MultiGraph(surviving, endpoints), provenance


def _joined(first: list[int] | None, second: list[int] | None) -> list[int]:
    """Union of two subtree interior node lists, extending the longer one so a chain stays linear.

    Order does not matter: the pendant move that reads the list sorts it.
    """
    if first is None:
        return [] if second is None else second
    if second is None:
        return first
    if len(first) >= len(second):
        first.extend(second)
        return first
    second.extend(first)
    return second


def reduce(
    graph: MultiGraph[EdgeId],
    preserved_nodes: AbstractSet[int],
    protected: AbstractSet[int] = frozenset(),
    *,
    pendant: PendantPolicy | None = None,
    series_ineligible: AbstractSet[int] = frozenset(),
    fold_leaves: bool | None = None,
    order: Sequence[int] | None = None,
    engine: Literal["c", "moves", "python", "rounds"] = "c",
) -> Reduced[EdgeId]:
    """Closure under the three simple reductions with a preserved node set.

    Components without a preserved node are removed whole first, before any move and
    whatever the pendant policy says: a component with no preserved node carries no
    question, so nothing in it is kept. Pendant deletion removes a non-preserved node
    with exactly one non-loop incidence unless its ``pendant`` action is
    ``keep``, and records its material on the neighbor if that action is
    ``absorb``. Series merge replaces a non-preserved, non-protected,
    series-eligible node with exactly two non-loop incidences to two distinct
    neighbors by one edge (loops do not count). Parallel merge replaces the
    edges between one endpoint pair, neither protected, by one edge. Self-loops
    take part in no move and leave with their node.

    Four per-node notions answer four different questions:

    ======================  =======  =========  ======================
    node is                 pendant  series     parallel at its edges
    ======================  =======  =========  ======================
    a preserved node              no       no         yes
    ``protected``           yes      no         no
    ``series_ineligible``   yes      no         yes
    ``pendant`` ``keep``    no       yes        yes
    ======================  =======  =========  ======================

    So a preserved node is the only notion that both survives every move and keeps
    its parallel edges mergeable; ``protected`` is ``series_ineligible`` plus
    the parallel block, and the two compose by union on the series question; a
    ``keep`` node is not a preserved node, since it may still be merged away in
    series, and a protected node is not preserved, since it may still be
    deleted as a pendant.

    ``pendant`` is a default action plus exceptions, see ``PendantPolicy``.
    ``fold_leaves`` is the deprecated shorthand for a uniform policy
    (``True`` is ``absorb``, ``False`` is ``discard``); giving both raises
    ``ValueError``.

    Candidates are processed in increasing node id, or in the given ``order``
    (unlisted nodes last). With no protected node and no ``keep`` action the
    residual and the folded material do not depend on that order, and the id
    order is the documented answer where they do.

    A protected node makes them order dependent through its parallel block,
    which can leave one of two competing nodes inert. A ``keep`` action makes
    them order dependent because it blocks the move that fires at degree one
    while leaving the series move that removes the node at degree two, so
    whether the node is reached before or after a neighbor's move decides its
    fate. A series-ineligible node does not: a node offers the pendant move at
    degree one and the series move at degree two, never both, and degrees only
    fall, so taking the series move away leaves a degree-two node inert instead
    of creating a competing pair.

    Every node named in ``preserved_nodes``, ``protected``, ``series_ineligible`` or
    the policy's exceptions must be a node of the graph. The residual of a
    reduction is a fixpoint: reducing it again with the same arguments changes
    nothing.

    The ``"c"`` engine runs the structural loop in the C tier and folds its
    operation log here; the ``"python"`` engine runs the worklist in Python;
    the ``"moves"`` and ``"rounds"`` engines run the loop here over C
    primitives on an opaque reduction state, one crossing per move and one
    per kind per round. All four produce the same residual, the same leaves
    per residual edge and the same folded payloads, and all but ``"rounds"``
    produce the very same provenance trees: a batch changes the order the
    merges happen in, which the series and parallel algebra absorbs only up
    to the shape of the tree. A caller-supplied ``order`` is a Python-engine
    feature and selects it whatever ``engine`` says, since the C work queue
    is fixed to increasing node index. ``"rounds"`` is quadratic on graphs that
    reduce from one end, such as a ladder, see ``_structural_log_rounds``.
    """
    if pendant is not None and fold_leaves is not None:
        message = "give either pendant or the deprecated fold_leaves, not both"
        raise ValueError(message)
    if pendant is None:
        pendant = PendantPolicy("discard" if fold_leaves is False else "absorb")
    node_set = set(graph.nodes)
    named = {*preserved_nodes, *protected, *series_ineligible, *pendant.exceptions}
    unknown = sorted(node_id for node_id in named if node_id not in node_set)
    if unknown:
        message = (
            "preserved nodes, protected nodes, series-ineligible nodes and pendant policy exceptions "
            f"must be nodes of the graph, unknown: {unknown}"
        )
        raise ValueError(message)
    if engine == "python" or order is not None:
        return _reduce_python(
            graph, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible, order=order
        )
    if engine == "moves":
        return _reduce_moves(graph, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible)
    if engine == "rounds":
        return _reduce_rounds(graph, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible)
    return _reduce_c(graph, preserved_nodes, protected, pendant=pendant, series_ineligible=series_ineligible)


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


def scenario(
    graph: MultiGraph[EdgeId],
    active: AbstractSet[EdgeId],
    removed: AbstractSet[EdgeId],
) -> Partition:
    """Apply a scenario by masking the removed edges and re-partitioning.

    No bridge assumption: parallel edges failing together split the block
    exactly like a single bridge would.
    """
    return Partition.from_components(graph, active - removed)
