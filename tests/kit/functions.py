"""The functions of the kit, one row each: the forms that run it, its result parts, and how a result is judged.

A row runs one pygraphc operation through each of its forms (module function, `Graph`, `GraphView` masked by edge
index and by branch id). A form may yield only part of the result, which its `sees` cuts out of the expected one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pygraphc
from pygraphc import Graph, GraphView

KIND_BY_PARAMETER = {
    "node_ids": "graph",
    "edges": "graph",
    "edges_or_src": "graph",
    "dst": "graph",
    "branch_ids": "graph",
    "directed": "graph",
    "source": "node",
    "target": "node",
    "sources": "nodes",
    "targets": "nodes",
    "weights": "value_per_edge",
    "capacities": "value_per_edge",
    "costs": "value_per_edge",
    "supplies": "value_per_node",
    "cutoff": "number",
}
"""The kind of an input by its parameter name: set by the graph, on the graph, or independent of it."""
MASK_INPUTS = {"excluded_nodes": "nodes", "excluded_edges": "edges"}
"""The inputs of the forms on a masked view; they are no parameters of the function itself."""

Result = dict[str, Any]


@dataclass(frozen=True)
class Inputs:
    """A request made ready for pygraphc: the graph's ids, its edges as pygraphc tuples, and the arguments."""

    directed: bool
    node_ids: list[int]
    edge_ids: list[int]
    edges: list[tuple[Any, ...]]
    arguments: dict[str, Any]

    @property
    def excluded_nodes(self) -> list[int]:
        return list(self.arguments.get("excluded_nodes", ()))

    @property
    def excluded_edges(self) -> list[int]:
        return list(self.arguments.get("excluded_edges", ()))

    @property
    def has_masks(self) -> bool:
        return bool(self.excluded_nodes or self.excluded_edges)

    def graph(self) -> Graph[int, int]:
        """The graph with the edge ids as branch ids."""
        return Graph(self.node_ids, self.edges, branch_ids=self.edge_ids, directed=self.directed)

    def view_by_edge_index(self) -> GraphView[int, int]:
        edge_index_by_edge_id = {edge_id: index for index, edge_id in enumerate(self.edge_ids)}
        view = self.graph().without_edges([edge_index_by_edge_id[edge_id] for edge_id in self.excluded_edges])
        return view.without_nodes(self.excluded_nodes)

    def view_by_branch_id(self) -> GraphView[int, int]:
        return self.graph().without_branches(self.excluded_edges).without_nodes(self.excluded_nodes)

    def values_per_edge(self, name: str) -> list[float]:
        """The values of the argument `name` in edge order."""
        values = self.arguments[name]
        return [values[edge_id] for edge_id in self.edge_ids]

    def kept_edges(self) -> list[tuple[int, list[int]]]:
        """The edge id and kept ends of every edge that is not excluded, in edge order."""
        excluded_nodes, excluded_edges = set(self.excluded_nodes), set(self.excluded_edges)
        return [
            (edge_id, [end for end in _ends(edge) if end not in excluded_nodes])
            for edge_id, edge in zip(self.edge_ids, self.edges, strict=True)
            if edge_id not in excluded_edges
        ]

    def has_kept_edge_at_an_excluded_node(self) -> bool:
        """Whether an edge that is not excluded has an excluded end, as multi-terminal edge cases 1 and 2 decide."""
        excluded_nodes, excluded_edges = set(self.excluded_nodes), set(self.excluded_edges)
        return any(
            set(_ends(edge)) & excluded_nodes
            for edge_id, edge in zip(self.edge_ids, self.edges, strict=True)
            if edge_id not in excluded_edges
        )


def _ends(edge: tuple[Any, ...]) -> list[int]:
    """The nodes of an edge's terminals, in terminal order."""
    return [end for part in edge for end in (part if isinstance(part, tuple) else (part,))]


def _whole(expected: Result, _inputs: Inputs) -> Result:
    return expected


@dataclass(frozen=True)
class Form:
    """One way to call a function; `sees` is the part of the expected result it yields."""

    name: str
    call: Callable[[Inputs], Result]
    sees: Callable[[Result, Inputs], Result] = _whole
    takes_masks: bool = True

    def takes(self, inputs: Inputs) -> bool:
        return self.takes_masks or not inputs.has_masks


@dataclass(frozen=True)
class Function:
    """A row: the module function whose signature gives the inputs, the result parts, the forms (the first one
    answers `adapter.py run`), and where more than one answer is right, the `check` that replaces equality.

    A check tests a property of the actual result against the confirmed one and searches nothing itself; where that
    would need an algorithm, the case takes a graph with one right answer instead.
    """

    name: str
    signature_of: Callable[..., Any]
    result: dict[str, str]
    forms: tuple[Form, ...]
    check: Callable[[Result, Result, Inputs], bool] | None = None


# --- connected_components ---


def _components_with_edges(components: Any) -> Result:
    return {"components": [sorted(nodes | branch_ids) for nodes, branch_ids in components]}


def _components(components: Any) -> Result:
    return {"components": [sorted(nodes) for nodes in components]}


def _nodes_only(expected: Result, inputs: Inputs) -> Result:
    node_ids = set(inputs.node_ids)
    return {"components": [[member for member in group if member in node_ids] for group in expected["components"]]}


def _component_of_each_node(inputs: Inputs) -> Result:
    view = inputs.view_by_edge_index()
    kept_nodes = [node_id for node_id in inputs.node_ids if node_id not in set(inputs.excluded_nodes)]
    return {"components": sorted({tuple(sorted(view.connected_component(node_id))) for node_id in kept_nodes})}


def _components_by_label(inputs: Inputs) -> Result:
    """Groups the nodes by their label, which must be the least index in their component, and -1 when excluded."""
    member_indices_by_label: dict[int, list[int]] = {}
    for index, label in enumerate(inputs.view_by_edge_index().component_labels()):
        if label != -1:
            member_indices_by_label.setdefault(label, []).append(index)
    for label, member_indices in member_indices_by_label.items():
        if label != member_indices[0]:
            raise ValueError(f"label {label} is not the least index of its component {member_indices}")
    return {
        "components": [[inputs.node_ids[index] for index in indices] for indices in member_indices_by_label.values()]
    }


def _flat_lists(inputs: Inputs) -> Result:
    sources, targets = [edge[0] for edge in inputs.edges], [edge[1] for edge in inputs.edges]
    return _components(pygraphc.connected_components(inputs.node_ids, sources, targets))


CONNECTED_COMPONENTS = Function(
    name="connected_components",
    signature_of=pygraphc.connected_components,
    result={"components": "groups"},
    forms=(
        Form(
            "by_edge_index",
            lambda inputs: _components_with_edges(inputs.view_by_edge_index().connected_components_with_branch_ids()),
        ),
        Form(
            "by_branch_id",
            lambda inputs: _components_with_edges(inputs.view_by_branch_id().connected_components_with_branch_ids()),
        ),
        Form(
            "nodes_by_edge_index",
            lambda inputs: _components(inputs.view_by_edge_index().connected_components()),
            _nodes_only,
        ),
        Form(
            "nodes_by_branch_id",
            lambda inputs: _components(inputs.view_by_branch_id().connected_components()),
            _nodes_only,
        ),
        Form("component_of_each_node", _component_of_each_node, _nodes_only),
        Form("component_labels", _components_by_label, _nodes_only),
        Form(
            "graph",
            lambda inputs: _components_with_edges(inputs.graph().connected_components_with_branch_ids()),
            takes_masks=False,
        ),
        Form(
            "module_pairs",
            lambda inputs: _components(pygraphc.connected_components(inputs.node_ids, inputs.edges)),
            _nodes_only,
            takes_masks=False,
        ),
        Form("module_flat_lists", _flat_lists, _nodes_only, takes_masks=False),
        Form(
            "module_with_branch_ids",
            lambda inputs: _components_with_edges(
                pygraphc.connected_components_with_branch_ids(inputs.node_ids, inputs.edges, inputs.edge_ids)
            ),
            takes_masks=False,
        ),
    ),
)


FUNCTION_BY_NAME = {function.name: function for function in (CONNECTED_COMPONENTS,)}
