"""Runs the cases of bridges, articulation points, blocks and two-edge-connected components, each drawn in its file.

A case expects one of four values. `bridges` is the set of edges whose removal separates their ends, checked by
`bridges` (as node pairs), `critical_edges` (as edge indices) and `bridges_with_branch_ids`. `articulation_points`
is the set of nodes whose removal separates other nodes. `blocks` are the biconnected components, each written as
its nodes and edges, `{a, b, c, e1, e2, e3}`: `biconnected_components` yields the nodes, `bcc_edge_labels` puts the
edges of one block under one label and gives -1 to an edge in no block. `two_edge_connected_components` are the nodes
that no single edge removal separates.

A case without `arguments` runs on the graph, on a view without masks and through the module function where there is
one. The optional `arguments` exclude edges (by index and by branch id, both give the same view) and nodes. An edge
at an excluded node joins nothing and is never a bridge, which is multi-terminal edge case 5 of the README, so the
runs of a case with such an edge carry the marker `multi_terminal_edge_case`.

Results are compared as sorted lists, so an element reported twice fails. Node ids, branch ids and indices are three
different ranges of numbers, so code that returns one where another is due fails too.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Generator, Iterable
from itertools import combinations
from pathlib import Path

import pytest
import yaml

from pygraphc import (
    Graph,
    GraphView,
    articulation_points,
    biconnected_components,
    bridges,
    two_edge_connected_components,
)

CASE_PREFIXES = ("bridges", "articulation-points", "blocks", "two-edge-connected-components")
CASES = {
    path.stem: path
    for prefix in CASE_PREFIXES
    for path in sorted((Path(__file__).parent / "cases").glob(f"{prefix}-*.yaml"))
}
NODE_ID_OFFSET = 1000
"""Node id of a node: its index plus this, so a node id is never mistaken for an index."""
BRANCH_ID_OFFSET = 100
"""Branch id of an edge: its index plus this, so a branch id is never mistaken for an index or a node id."""

Group = tuple[str, ...]
"""A set of nodes and edges as their sorted names."""


class _ModuleFunctions:
    """The module functions on node ids and edge pairs, called like the methods of the graph."""

    def __init__(self, node_ids: list[int], edges: list[tuple[int, int]]) -> None:
        self.node_ids, self.edges = node_ids, edges

    def bridges(self) -> list[tuple[int, int]]:
        return bridges(self.node_ids, self.edges)

    def articulation_points(self) -> set[int]:
        return articulation_points(self.node_ids, self.edges)

    def biconnected_components(self) -> Generator[set[int], None, None]:
        return biconnected_components(self.node_ids, self.edges)

    def two_edge_connected_components(self) -> Generator[set[int], None, None]:
        return two_edge_connected_components(self.node_ids, self.edges)


class _Case:
    """A case file read into node ids, edge pairs and branch ids, with its expected value."""

    def __init__(self, case_id: str) -> None:
        data = yaml.safe_load(CASES[case_id].read_text())
        self.node_names: list[str] = [node["id"] for node in data["graph"]["nodes"]]
        self.edge_names: list[str] = [edge["id"] for edge in data["graph"]["edges"]]
        self.ends_by_edge: dict[str, tuple[str, str]] = {
            edge["id"]: (edge["from"], edge["to"]) for edge in data["graph"]["edges"]
        }
        self.node_id = {name: index + NODE_ID_OFFSET for index, name in enumerate(self.node_names)}
        self.edge_index = {name: index for index, name in enumerate(self.edge_names)}
        self.edges = [(self.node_id[source], self.node_id[target]) for source, target in self.ends_by_edge.values()]
        self.branch_ids = [index + BRANCH_ID_OFFSET for index in range(len(self.edges))]
        arguments = data.get("arguments") or {}
        self.excluded_edges: set[str] = set(arguments.get("excluded_edges") or ())
        self.excluded_nodes: set[str] = set(arguments.get("excluded_nodes") or ())
        self.masked = bool(self.excluded_edges or self.excluded_nodes)
        ((self.key, expected),) = data["expected"].items()
        self.expected: list[Group] = (
            _sorted(expected) if self.key in GROUPED_KEYS else _sorted([name] for name in expected)
        )

    def subject(self, form: str) -> Graph[int, int] | GraphView[int, int] | _ModuleFunctions:
        """The graph, the module functions, or a view with the excluded edges given by index or by branch id."""
        graph = Graph(list(self.node_id.values()), self.edges, branch_ids=self.branch_ids)
        if form == "graph":
            return graph
        if form == "module":
            return _ModuleFunctions(list(self.node_id.values()), self.edges)
        if form == "by_branch_id":
            view = graph.without_branches([self.branch_ids[self.edge_index[name]] for name in self.excluded_edges])
        else:
            view = graph.without_edges([self.edge_index[name] for name in self.excluded_edges])
        return view.without_nodes([self.node_id[name] for name in self.excluded_nodes])

    def view(self, form: str) -> Graph[int, int] | GraphView[int, int]:
        """The subject of a form that is not the module functions."""
        subject = self.subject(form)
        assert not isinstance(subject, _ModuleFunctions)
        return subject

    def kept_nodes(self) -> list[str]:
        return [name for name in self.node_names if name not in self.excluded_nodes]

    def kept_edges(self) -> list[str]:
        """The edges neither excluded nor at an excluded node: the only ones that join anything."""
        return [
            name
            for name in self.edge_names
            if name not in self.excluded_edges and not set(self.ends_by_edge[name]) & self.excluded_nodes
        ]

    def has_edge_at_an_excluded_node(self) -> bool:
        """Whether an edge that is not excluded has an excluded end, which multi-terminal edge case 5 decides."""
        return any(
            name not in self.excluded_edges and set(self.ends_by_edge[name]) & self.excluded_nodes
            for name in self.edge_names
        )

    def names(self, node_ids: Iterable[int], branch_ids: Iterable[int] = ()) -> list[str]:
        """The names in the case file of the given node ids and branch ids."""
        return [self.node_names[node_id - NODE_ID_OFFSET] for node_id in node_ids] + [
            self.edge_names[branch_id - BRANCH_ID_OFFSET] for branch_id in branch_ids
        ]

    def ends(self, edge_name: str) -> Group:
        return tuple(sorted(self.ends_by_edge[edge_name]))

    def expected_edges(self) -> list[str]:
        return [name for (name,) in self.expected]

    def expected_nodes(self) -> list[Group]:
        return _sorted([name for name in group if name in self.node_id] for group in self.expected)


GROUPED_KEYS = {"blocks", "two_edge_connected_components"}
"""The expected values that are groups of elements; the others are sets of single elements."""


def _sorted(groups: Iterable[Collection[str]]) -> list[Group]:
    """The groups as sorted tuples in sorted order, each as often as it occurs."""
    return sorted(tuple(sorted(group)) for group in groups)


def _parameters(key: str, forms: Callable[[_Case], list[str]]) -> list[object]:
    """One run per form of each case expecting `key`, those depending on a multi-terminal edge case marked."""
    parameters: list[object] = []
    for case_id in CASES:
        case = _Case(case_id)
        if case.key == key:
            marks = [pytest.mark.multi_terminal_edge_case] if case.has_edge_at_an_excluded_node() else []
            parameters.extend(pytest.param(case_id, form, marks=marks) for form in forms(case))
    return parameters


def _views(case: _Case) -> list[str]:
    """The graph and a view without masks for a case without arguments, else the view by edge index and branch id."""
    return ["by_edge_index", "by_branch_id"] if case.masked else ["graph", "view"]


def _views_and_module(case: _Case) -> list[str]:
    return _views(case) + ([] if case.masked else ["module"])


@pytest.mark.parametrize(("case_id", "form"), _parameters("bridges", _views_and_module))
def test_bridges(case_id: str, form: str) -> None:
    """`bridges` returns the ends of each expected bridge once."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    pairs = _sorted(case.names(ends) for ends in case.subject(form).bridges())

    # --- Assert ---
    assert pairs == _sorted(case.ends(name) for name in case.expected_edges())


@pytest.mark.parametrize(("case_id", "form"), _parameters("bridges", _views))
def test_critical_edges(case_id: str, form: str) -> None:
    """`critical_edges` returns the index of each expected bridge once."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    edge_names = _sorted([case.edge_names[edge_index]] for edge_index in case.view(form).critical_edges())

    # --- Assert ---
    assert edge_names == case.expected


@pytest.mark.parametrize(("case_id", "form"), _parameters("bridges", _views))
def test_bridges_with_branch_ids(case_id: str, form: str) -> None:
    """`bridges_with_branch_ids` returns the branch id of each expected bridge once, with the bridge's ends."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    bridges_with_ends = sorted(
        (case.names([], [branch_id])[0], tuple(sorted(case.names([first_node_id, second_node_id]))))
        for first_node_id, second_node_id, branch_id in case.view(form).bridges_with_branch_ids()
    )

    # --- Assert ---
    assert bridges_with_ends == sorted((name, case.ends(name)) for name in case.expected_edges())


@pytest.mark.parametrize(("case_id", "form"), _parameters("articulation_points", _views_and_module))
def test_articulation_points(case_id: str, form: str) -> None:
    """`articulation_points` returns the expected nodes."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    points = _sorted([name] for name in case.names(case.subject(form).articulation_points()))

    # --- Assert ---
    assert points == case.expected


@pytest.mark.parametrize(("case_id", "form"), _parameters("blocks", _views_and_module))
def test_biconnected_components(case_id: str, form: str) -> None:
    """`biconnected_components` yields the nodes of each expected block once."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    blocks = _sorted(case.names(block) for block in case.subject(form).biconnected_components())

    # --- Assert ---
    assert blocks == case.expected_nodes()


@pytest.mark.parametrize(("case_id", "form"), _parameters("blocks", _views))
def test_bcc_edge_labels(case_id: str, form: str) -> None:
    """`bcc_edge_labels` gives the edges of each expected block one label of their own, and -1 to every other edge."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    members_by_label: dict[int, set[str]] = {}
    for edge_name, label in zip(case.edge_names, case.view(form).bcc_edge_labels(), strict=True):
        if label != -1:
            members_by_label.setdefault(label, set()).update({edge_name, *case.ends_by_edge[edge_name]})

    # --- Assert ---
    assert _sorted(members_by_label.values()) == case.expected


@pytest.mark.parametrize(
    ("case_id", "form"), _parameters("two_edge_connected_components", lambda case: ["graph", "module"])
)
def test_two_edge_connected_components(case_id: str, form: str) -> None:
    """`two_edge_connected_components` yields the nodes of each expected component once; views do not offer it."""
    # --- Input ---
    case = _Case(case_id)
    assert not case.masked, "a view does not offer two_edge_connected_components"
    subject = case.subject(form)
    assert not isinstance(subject, GraphView)

    # --- Execution ---
    components = _sorted(case.names(component) for component in subject.two_edge_connected_components())

    # --- Assert ---
    assert components == case.expected_nodes()


def _joined(nodes: Iterable[str], edges: Iterable[Group]) -> dict[str, str]:
    """The representative of every node once the edges join their ends; an edge at a missing node joins nothing."""
    parent = {name: name for name in nodes}

    def root(name: str) -> str:
        while parent[name] != name:
            name = parent[name]
        return name

    for source, target in edges:
        if source in parent and target in parent:
            parent[root(source)] = root(target)
    return {name: root(name) for name in parent}


def _part_count(nodes: Iterable[str], edges: Iterable[Group]) -> int:
    return len(set(_joined(nodes, edges).values()))


def _bridges_by_hand(case: _Case) -> Iterable[Collection[str]]:
    """The kept edges whose ends no longer meet once the edge is gone."""
    kept_edges = case.kept_edges()

    def is_bridge(edge_name: str) -> bool:
        joined = _joined(case.kept_nodes(), [case.ends(other) for other in kept_edges if other != edge_name])
        source, target = case.ends_by_edge[edge_name]
        return joined[source] != joined[target]

    return [(name,) for name in kept_edges if is_bridge(name)]


def _articulation_points_by_hand(case: _Case) -> Iterable[Collection[str]]:
    """The kept nodes whose removal leaves the other kept nodes in more parts than before."""
    kept_nodes, kept_ends = case.kept_nodes(), [case.ends(name) for name in case.kept_edges()]
    parts = _part_count(kept_nodes, kept_ends)
    return [
        (name,)
        for name in kept_nodes
        if _part_count([other for other in kept_nodes if other != name], kept_ends) > parts
    ]


def _blocks_by_hand(case: _Case) -> Iterable[Collection[str]]:
    """The largest sets of kept edges, self-loops aside, whose nodes stay connected without any one of their nodes."""
    edges = [name for name in case.kept_edges() if len(set(case.ends_by_edge[name])) == 2]

    def nodes_of(edge_set: Collection[str]) -> set[str]:
        return {end for name in edge_set for end in case.ends_by_edge[name]}

    def is_block(edge_set: Collection[str]) -> bool:
        nodes = nodes_of(edge_set)
        return all(_part_count(nodes - {removed}, [case.ends(name) for name in edge_set]) == 1 for removed in nodes)

    blocks = [
        set(edge_set)
        for size in range(1, len(edges) + 1)
        for edge_set in combinations(edges, size)
        if is_block(edge_set)
    ]
    return [(*block, *nodes_of(block)) for block in blocks if not any(block < other for other in blocks)]


def _two_edge_connected_components_by_hand(case: _Case) -> Iterable[Collection[str]]:
    """The kept nodes grouped by staying connected after the removal of no edge and of any single kept edge."""
    kept_nodes, kept_edges = case.kept_nodes(), case.kept_edges()
    joined_without = [
        _joined(kept_nodes, [case.ends(other) for other in kept_edges if other != removed])
        for removed in [None, *kept_edges]
    ]
    groups: dict[Group, list[str]] = {}
    for name in kept_nodes:
        groups.setdefault(tuple(joined[name] for joined in joined_without), []).append(name)
    return list(groups.values())


BY_HAND: dict[str, Callable[[_Case], Iterable[Collection[str]]]] = {
    "bridges": _bridges_by_hand,
    "articulation_points": _articulation_points_by_hand,
    "blocks": _blocks_by_hand,
    "two_edge_connected_components": _two_edge_connected_components_by_hand,
}
"""Per expected value, its computation by the definition, without the library."""


@pytest.mark.parametrize("case_id", list(CASES))
def test_expected_value_by_hand(case_id: str) -> None:
    """Computing the expected value by its definition on the kept nodes and edges, without the library, agrees."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    by_hand = _sorted(BY_HAND[case.key](case))

    # --- Assert ---
    assert by_hand == case.expected
