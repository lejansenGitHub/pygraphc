"""Runs the cases of the connected components: small graphs with their components, each drawn and explained in its file.

A component is written as a set of the nodes it holds and the edges whose branch ids it collects,
`{a, b, c, e1, e2}`: `connected_components` returns the nodes, `connected_components_with_branch_ids` both. The
optional `arguments` exclude edges (by index and by branch id, both give the same view) and nodes; an excluded node
breaks connectivity, but its edges stay collected by the component of their other end. That and an edge with both
ends excluded belonging to no component are multi-terminal edge cases 2 and 1 of the README, so the runs of a case
with such an edge carry the marker `multi_terminal_edge_case`.

Components are compared as sorted lists, so a component yielded twice fails. Node ids, branch ids and indices are
three different ranges of numbers, so code that returns one where another is due fails too.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from pathlib import Path

import pytest
import yaml

import pygraphc
from pygraphc import Graph, GraphView, connected_components, connected_components_with_branch_ids

CASES = {path.stem: path for path in sorted((Path(__file__).parent / "cases").glob("connected-components-*.yaml"))}
UNMASKED_CASES = [case_id for case_id, path in CASES.items() if "arguments" not in yaml.safe_load(path.read_text())]
NODE_ID_OFFSET = 1000
"""Node id of a node: its index plus this, so a node id is never mistaken for an index."""
BRANCH_ID_OFFSET = 100
"""Branch id of an edge: its index plus this, so a branch id is never mistaken for an index or a node id."""

Component = tuple[str, ...]
"""A component as the sorted ids of its nodes, and of its edges where asked."""


class _Case:
    """A case file read into node ids, edge pairs and branch ids, with its expected components."""

    def __init__(self, case_id: str) -> None:
        data = yaml.safe_load(CASES[case_id].read_text())
        self.node_names: list[str] = [node["id"] for node in data["graph"]["nodes"]]
        self.edge_names: list[str] = [edge["id"] for edge in data["graph"]["edges"]]
        self.node_id = {name: index + NODE_ID_OFFSET for index, name in enumerate(self.node_names)}
        self.edge_index = {name: index for index, name in enumerate(self.edge_names)}
        self.edges = [(self.node_id[edge["from"]], self.node_id[edge["to"]]) for edge in data["graph"]["edges"]]
        self.branch_ids = [index + BRANCH_ID_OFFSET for index in range(len(self.edges))]
        arguments = data.get("arguments") or {}
        self.excluded_edges: set[str] = set(arguments.get("excluded_edges") or ())
        self.excluded_nodes: set[str] = set(arguments.get("excluded_nodes") or ())
        self.expected: list[Component] = _sorted(data["expected"]["components"])

    def graph(self) -> Graph[int, int]:
        return Graph(list(self.node_id.values()), self.edges, branch_ids=self.branch_ids)

    def view_by_edge_index(self) -> GraphView[int, int]:
        view = self.graph().without_edges([self.edge_index[name] for name in self.excluded_edges])
        return view.without_nodes([self.node_id[name] for name in self.excluded_nodes])

    def view_by_branch_id(self) -> GraphView[int, int]:
        view = self.graph().without_branches([self.branch_ids[self.edge_index[name]] for name in self.excluded_edges])
        return view.without_nodes([self.node_id[name] for name in self.excluded_nodes])

    def has_edge_at_an_excluded_node(self) -> bool:
        """Whether a kept edge has an excluded end, which the multi-terminal edge cases 1 and 2 decide."""
        return any(
            name not in self.excluded_edges and set(self.names(ends)) & self.excluded_nodes
            for name, ends in zip(self.edge_names, self.edges, strict=True)
        )

    def expected_nodes(self) -> list[Component]:
        return _sorted([name for name in component if name in self.node_id] for component in self.expected)

    def names(self, node_ids: Iterable[int], branch_ids: Iterable[int] = ()) -> list[str]:
        """The names in the case file of the given node ids and branch ids."""
        return [self.node_names[node_id - NODE_ID_OFFSET] for node_id in node_ids] + [
            self.edge_names[branch_id - BRANCH_ID_OFFSET] for branch_id in branch_ids
        ]


def _sorted(components: Iterable[Collection[str]]) -> list[Component]:
    """The components as sorted tuples in sorted order, each as often as it occurs."""
    return sorted(tuple(sorted(component)) for component in components)


def _parameters(case_ids: list[str]) -> list[object]:
    """The case ids, those depending on a multi-terminal edge case marked as such."""
    return [
        pytest.param(case_id, marks=pytest.mark.multi_terminal_edge_case)
        if _Case(case_id).has_edge_at_an_excluded_node()
        else case_id
        for case_id in case_ids
    ]


ALL_CASES = _parameters(list(CASES))
VIEWS = pytest.mark.parametrize(
    "view_of", [_Case.view_by_edge_index, _Case.view_by_branch_id], ids=["by_edge_index", "by_branch_id"]
)


@VIEWS
@pytest.mark.parametrize("case_id", ALL_CASES)
def test_connected_components(case_id: str, view_of: Callable[[_Case], GraphView[int, int]]) -> None:
    """`connected_components` of the view yields the nodes of each expected component, each once."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    components = _sorted(case.names(component) for component in view_of(case).connected_components())

    # --- Assert ---
    assert components == case.expected_nodes()


@VIEWS
@pytest.mark.parametrize("case_id", ALL_CASES)
def test_connected_components_with_branch_ids(case_id: str, view_of: Callable[[_Case], GraphView[int, int]]) -> None:
    """`connected_components_with_branch_ids` yields the nodes and collected edges of each expected component, once."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    components = _sorted(
        case.names(nodes, branch_ids) for nodes, branch_ids in view_of(case).connected_components_with_branch_ids()
    )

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
        name: tuple(sorted(case.names(view.connected_component(case.node_id[name]))))
        for name in case.node_names
        if name not in case.excluded_nodes
    }

    # --- Assert ---
    assert component_by_node == {name: component for component in case.expected_nodes() for name in component}


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_component_labels(case_id: str) -> None:
    """`component_labels` gives each node the least index of its expected component, and -1 to an excluded node."""
    # --- Input ---
    case = _Case(case_id)

    # --- Execution ---
    labels = list(case.view_by_edge_index().component_labels())

    # --- Assert ---
    least_index = {
        name: min(case.node_names.index(member) for member in component)
        for component in case.expected_nodes()
        for name in component
    }
    assert labels == [least_index.get(name, -1) for name in case.node_names]


@pytest.mark.parametrize("case_id", UNMASKED_CASES)
def test_module_functions(case_id: str) -> None:
    """The module functions, with edges as pairs and as two flat lists, give the same components as the graph."""
    # --- Input ---
    case = _Case(case_id)
    node_ids = list(case.node_id.values())
    sources, targets = [source for source, _ in case.edges], [target for _, target in case.edges]

    # --- Execution ---
    by_pairs = _sorted(case.names(component) for component in connected_components(node_ids, case.edges))
    by_lists = _sorted(case.names(component) for component in connected_components(node_ids, sources, targets))
    with_branch_ids = _sorted(
        case.names(nodes, branch_ids)
        for nodes, branch_ids in connected_components_with_branch_ids(node_ids, case.edges, case.branch_ids)
    )

    # --- Assert ---
    assert by_pairs == case.expected_nodes()
    assert by_lists == case.expected_nodes()
    assert with_branch_ids == case.expected


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_expected_components_by_hand(case_id: str) -> None:
    """Joining the ends of every kept edge, without the library, gives the expected components and collected edges."""
    # --- Input ---
    case = _Case(case_id)
    parent = {name: name for name in case.node_names if name not in case.excluded_nodes}
    kept_edges = [
        (name, *case.names(ends))
        for name, ends in zip(case.edge_names, case.edges, strict=True)
        if name not in case.excluded_edges
    ]

    def root(name: str) -> str:
        while parent[name] != name:
            name = parent[name]
        return name

    # --- Execution ---
    for _, source, target in kept_edges:
        if source in parent and target in parent:
            parent[root(source)] = root(target)
    members: dict[str, list[str]] = {}
    for name in parent:
        members.setdefault(root(name), []).append(name)
    for edge_name, source, target in kept_edges:
        kept_ends = [end for end in (source, target) if end in parent]
        if kept_ends:
            members[root(kept_ends[0])].append(edge_name)

    # --- Assert ---
    assert _sorted(members.values()) == case.expected


def test_both_strategies_case_still_reaches_both_strategies() -> None:
    """The case for the two strategies of `connected_component` still has one component collected by each.

    Which strategy collects a component hangs on `_LARGE_COMPONENT_SHARE`; if it changes, the case would stay green
    while no longer reaching the scan of several members, so this fails instead and names the case to redraw.
    """
    # --- Input ---
    case = _Case("connected-components-both-strategies")
    most_scanned = len(case.node_names) // pygraphc._LARGE_COMPONENT_SHARE

    # --- Execution ---
    sizes = sorted(len(component) for component in case.expected_nodes())

    # --- Assert ---
    assert any(size > most_scanned for size in sizes), "no component is collected by the label pass"
    assert any(1 < size <= most_scanned for size in sizes), "no component of several members is scanned"
