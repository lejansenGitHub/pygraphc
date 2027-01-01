"""Runs the cases of the connected components: small graphs with their components, each drawn and explained in its file.

A component is written as a set of the nodes it holds and the edges whose branch ids it collects,
`{a, b, c, e1, e2}`: `connected_components` returns the nodes, `connected_components_with_branch_ids` both. The
optional `arguments` exclude edges (by index and by branch id, both give the same view) and nodes; an excluded node
breaks connectivity, but its edges stay collected by the component of their other end. That and an edge with both
ends excluded belonging to no component are multi-terminal edge cases 2 and 1 of the README, so the runs of a case
with such an edge carry the marker `multi_terminal_edge_case`.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pytest
import yaml

import pygraphc
from pygraphc import Graph, GraphView, connected_components, connected_components_with_branch_ids

CASES = {path.stem: path for path in sorted((Path(__file__).parent / "cases").glob("connected-components-*.yaml"))}
UNMASKED_CASES = [case_id for case_id, path in CASES.items() if "arguments" not in yaml.safe_load(path.read_text())]
BRANCH_ID_OFFSET = 100
"""Branch id of an edge: its index plus this, so a branch id is never mistaken for an index."""


class _Case:
    """A case file read into node and edge indices, with the expected components as sets of element ids."""

    def __init__(self, case_id: str) -> None:
        data = yaml.safe_load(CASES[case_id].read_text())
        self.node_ids: list[str] = [node["id"] for node in data["graph"]["nodes"]]
        self.edge_ids: list[str] = [edge["id"] for edge in data["graph"]["edges"]]
        self.node_index = {node_id: index for index, node_id in enumerate(self.node_ids)}
        self.edge_index = {edge_id: index for index, edge_id in enumerate(self.edge_ids)}
        self.edges = [(self.node_index[edge["from"]], self.node_index[edge["to"]]) for edge in data["graph"]["edges"]]
        arguments = data.get("arguments") or {}
        self.excluded_edges: set[str] = set(arguments.get("excluded_edges") or ())
        self.excluded_nodes: set[str] = set(arguments.get("excluded_nodes") or ())
        self.expected: set[frozenset[str]] = {frozenset(component) for component in data["expected"]["components"]}

    def graph(self) -> Graph[int, int]:
        return Graph(
            list(range(len(self.node_ids))),
            self.edges,
            branch_ids=[index + BRANCH_ID_OFFSET for index in range(len(self.edges))],
        )

    def view_by_edge_index(self) -> GraphView[int, int]:
        view = self.graph().without_edges([self.edge_index[edge_id] for edge_id in self.excluded_edges])
        return view.without_nodes([self.node_index[node_id] for node_id in self.excluded_nodes])

    def view_by_branch_id(self) -> GraphView[int, int]:
        branch_ids = [self.edge_index[edge_id] + BRANCH_ID_OFFSET for edge_id in self.excluded_edges]
        view = self.graph().without_branches(branch_ids)
        return view.without_nodes([self.node_index[node_id] for node_id in self.excluded_nodes])

    def has_edge_at_an_excluded_node(self) -> bool:
        """Whether a kept edge has an excluded end, which the multi-terminal edge cases 1 and 2 decide."""
        return any(
            edge_id not in self.excluded_edges and {self.node_ids[source], self.node_ids[target]} & self.excluded_nodes
            for edge_id, (source, target) in zip(self.edge_ids, self.edges, strict=True)
        )

    def expected_nodes(self) -> set[frozenset[str]]:
        return {component & set(self.node_ids) for component in self.expected}

    def ids(self, node_indices: Collection[int], branch_ids: Collection[int] = ()) -> frozenset[str]:
        """The element ids of the given node indices and branch ids."""
        return frozenset({self.node_ids[index] for index in node_indices}) | {
            self.edge_ids[branch_id - BRANCH_ID_OFFSET] for branch_id in branch_ids
        }


def _parameters(case_ids: list[str]) -> list[object]:
    """The case ids, those depending on a multi-terminal edge case marked as such."""
    return [
        pytest.param(case_id, marks=pytest.mark.multi_terminal_edge_case)
        if _Case(case_id).has_edge_at_an_excluded_node()
        else case_id
        for case_id in case_ids
    ]


ALL_CASES = _parameters(list(CASES))


@pytest.mark.parametrize("view_of", ["view_by_edge_index", "view_by_branch_id"])
@pytest.mark.parametrize("case_id", ALL_CASES)
def test_connected_components(case_id: str, view_of: str) -> None:
    """`connected_components` of the view yields the nodes of each expected component."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    components = {case.ids(component) for component in getattr(case, view_of)().connected_components()}

    # --- Assert ---
    assert components == case.expected_nodes()


@pytest.mark.parametrize("view_of", ["view_by_edge_index", "view_by_branch_id"])
@pytest.mark.parametrize("case_id", ALL_CASES)
def test_connected_components_with_branch_ids(case_id: str, view_of: str) -> None:
    """`connected_components_with_branch_ids` yields the nodes and the collected edges of each expected component."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    view = getattr(case, view_of)()
    components = {case.ids(nodes, branch_ids) for nodes, branch_ids in view.connected_components_with_branch_ids()}

    # --- Assert ---
    assert components == case.expected


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_connected_component_of_each_node(case_id: str) -> None:
    """`connected_component(node)` of every node that is not excluded is the nodes of its expected component."""
    # --- Input ---
    case = _Case(case_id)
    view = case.view_by_edge_index()

    # --- Execution ---
    component_by_node = {
        node_id: case.ids(view.connected_component(case.node_index[node_id]))
        for node_id in case.node_ids
        if node_id not in case.excluded_nodes
    }

    # --- Assert ---
    expected_by_node = {node_id: component for component in case.expected_nodes() for node_id in component}
    assert component_by_node == expected_by_node


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_component_labels(case_id: str) -> None:
    """`component_labels` gives each node the least index of its expected component, and -1 to an excluded node."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    labels = list(case.view_by_edge_index().component_labels())

    # --- Assert ---
    least_index = {
        node_id: min(case.node_index[member] for member in component)
        for component in case.expected_nodes()
        for node_id in component
    }
    assert labels == [least_index.get(node_id, -1) for node_id in case.node_ids]


@pytest.mark.parametrize("case_id", UNMASKED_CASES)
def test_module_functions(case_id: str) -> None:
    """The module functions, with edges as pairs and as two flat lists, give the same components as the graph."""
    # --- Input ---
    case = _Case(case_id)
    node_indices = list(range(len(case.node_ids)))
    sources, targets = [source for source, _ in case.edges], [target for _, target in case.edges]
    branch_ids = [index + BRANCH_ID_OFFSET for index in range(len(case.edges))]

    # --- Execution ---
    by_pairs = {case.ids(component) for component in connected_components(node_indices, case.edges)}
    by_lists = {case.ids(component) for component in connected_components(node_indices, sources, targets)}
    with_branch_ids = {
        case.ids(nodes, branches)
        for nodes, branches in connected_components_with_branch_ids(node_indices, case.edges, branch_ids)
    }

    # --- Assert ---
    assert by_pairs == by_lists == case.expected_nodes()
    assert with_branch_ids == case.expected


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_expected_components_by_hand(case_id: str) -> None:
    """Joining the ends of every kept edge, without the library, gives the expected components and collected edges."""
    # --- Input ---
    case = _Case(case_id)
    parent = {node_id: node_id for node_id in case.node_ids if node_id not in case.excluded_nodes}
    kept_edges = [
        (edge_id, case.node_ids[source], case.node_ids[target])
        for edge_id, (source, target) in zip(case.edge_ids, case.edges, strict=True)
        if edge_id not in case.excluded_edges
    ]

    def root(node_id: str) -> str:
        while parent[node_id] != node_id:
            node_id = parent[node_id]
        return node_id

    # --- Execution ---
    for _, source, target in kept_edges:
        if source in parent and target in parent:
            parent[root(source)] = root(target)
    members: dict[str, set[str]] = {}
    for node_id in parent:
        members.setdefault(root(node_id), set()).add(node_id)
    for edge_id, source, target in kept_edges:
        kept_ends = [end for end in (source, target) if end in parent]
        if kept_ends:
            members[root(kept_ends[0])].add(edge_id)

    # --- Assert ---
    assert {frozenset(component) for component in members.values()} == case.expected


def test_both_strategies_case_still_reaches_both_strategies() -> None:
    """The case for the two strategies of `connected_component` still has one component collected by each.

    Which strategy collects a component hangs on `_LARGE_COMPONENT_SHARE`; if it changes, the case would stay green
    while no longer reaching the scan of several members, so this fails instead and names the case to redraw.
    """
    # --- Input ---
    case = _Case("connected-components-both-strategies")
    most_scanned = len(case.node_ids) // pygraphc._LARGE_COMPONENT_SHARE

    # --- Execution ---
    sizes = sorted(len(component) for component in case.expected_nodes())

    # --- Assert ---
    assert any(size > most_scanned for size in sizes), "no component is collected by the label pass"
    assert any(1 < size <= most_scanned for size in sizes), "no component of several members is scanned"
