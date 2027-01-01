"""The functions of the kit, one row each: the forms that run it, its result parts, and how a result is judged.

A row runs one pygraphc operation through each of its forms (module function, `Graph`, `GraphView` masked by edge
index and by branch id). A form may yield only part of the result, which its `sees` cuts out of the expected one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
    "node_simple": "flag",
    "ignore_self_loops": "flag",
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

    def values_per_edge(self, name: str) -> list[Any]:
        return self._values_in_order(name, self.edge_ids, "edges")

    def values_per_node(self, name: str) -> list[Any]:
        return self._values_in_order(name, self.node_ids, "nodes")

    def _values_in_order(self, name: str, ids: list[int], elements: str) -> list[Any]:
        """The values of the argument `name` in the order of `ids`; refuses ids without a value."""
        values = self.arguments[name]
        without_value = [element_id for element_id in ids if element_id not in values]
        if without_value:
            raise ValueError(f"{name} has no value for the {elements} {without_value}")
        return [values[element_id] for element_id in ids]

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
    """One way to call a function; `sees` is the part of the expected result it yields, and `directed` the only
    direction of graph it runs on where it has one (a module function builds its graph in one direction).
    """

    name: str
    call: Callable[[Inputs], Result]
    sees: Callable[[Result, Inputs], Result] = _whole
    takes_masks: bool = True
    directed: bool | None = None

    def takes(self, inputs: Inputs) -> bool:
        return (self.takes_masks or not inputs.has_masks) and self.directed in {None, inputs.directed}


@dataclass(frozen=True)
class Function:
    """A row: the module function whose signature gives the inputs, the result parts, the forms (the first one
    answers `adapter.py run`), and where more than one answer is right, the `check` that replaces equality.

    A check tests a property of the actual result against the confirmed one and searches nothing itself; where that
    would need an algorithm, the case takes a graph with one right answer instead, and `ties` tells the person who
    confirms a result so.
    """

    name: str
    signature_of: Callable[..., Any]
    result: dict[str, str]
    forms: tuple[Form, ...]
    check: Callable[[Result, Result, Inputs], bool] | None = None
    ties: str | None = None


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
            directed=False,
        ),
        Form("module_flat_lists", _flat_lists, _nodes_only, takes_masks=False, directed=False),
        Form(
            "module_with_branch_ids",
            lambda inputs: _components_with_edges(
                pygraphc.connected_components_with_branch_ids(inputs.node_ids, inputs.edges, inputs.edge_ids)
            ),
            takes_masks=False,
            directed=False,
        ),
    ),
)


# --- shortest_path ---


def _step_lengths(inputs: Inputs) -> dict[tuple[int, int], float]:
    """The least weight of a kept edge from one kept node to another, both ways unless directed."""
    weight_by_edge_id = dict(zip(inputs.edge_ids, inputs.values_per_edge("weights"), strict=True))
    step_lengths: dict[tuple[int, int], float] = {}
    for edge_id, ends in inputs.kept_edges():
        if len(ends) != 2 or ends[0] == ends[1]:
            continue
        steps = [(ends[0], ends[1])] if inputs.directed else [(ends[0], ends[1]), (ends[1], ends[0])]
        for step in steps:
            step_lengths[step] = min(step_lengths.get(step, float("inf")), weight_by_edge_id[edge_id])
    return step_lengths


def _length(path: Sequence[int], step_lengths: Mapping[tuple[int, int], float]) -> float:
    """The length of a path, infinite where two of its nodes are not joined."""
    return sum(step_lengths.get(step, float("inf")) for step in zip(path, path[1:], strict=False))


def _is_a_shortest_path(expected: Result, actual: Result, inputs: Inputs) -> bool:
    """A path along kept edges from source to target, as short as the expected one; none when none is expected."""
    expected_path, actual_path = expected["path"], actual["path"]
    if not expected_path or not actual_path:
        return bool(expected_path == actual_path)
    step_lengths = _step_lengths(inputs)
    ends_right = actual_path[0] == inputs.arguments["source"] and actual_path[-1] == inputs.arguments["target"]
    return bool(ends_right) and _length(actual_path, step_lengths) == _length(expected_path, step_lengths)


def _path_on(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    arguments = inputs.arguments
    return {"path": graph.shortest_path(inputs.values_per_edge("weights"), arguments["source"], arguments["target"])}


def _path_by_module(inputs: Inputs) -> Result:
    arguments = inputs.arguments
    weights = inputs.values_per_edge("weights")
    return {
        "path": pygraphc.shortest_path(inputs.node_ids, inputs.edges, weights, arguments["source"], arguments["target"])
    }


SHORTEST_PATH = Function(
    name="shortest_path",
    signature_of=pygraphc.shortest_path,
    result={"path": "sequence"},
    forms=(
        Form("by_edge_index", lambda inputs: _path_on(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _path_on(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _path_on(inputs.graph(), inputs), takes_masks=False),
        Form("module", _path_by_module, takes_masks=False, directed=False),
    ),
    check=_is_a_shortest_path,
)

# --- bridges ---


def _bridges_at(edge_indices: Sequence[int], inputs: Inputs) -> Result:
    return {"bridges": [inputs.edge_ids[edge_index] for edge_index in edge_indices]}


def _bridges_with_ends(bridges: Sequence[tuple[int, int, int]]) -> Result:
    return {"bridges": [[branch_id, *sorted((first_end, second_end))] for first_end, second_end, branch_id in bridges]}


def _bridges_as_pairs(pairs: Sequence[tuple[int, int]]) -> Result:
    return {"bridges": [sorted(pair) for pair in pairs]}


def _ends_by_edge_id(inputs: Inputs) -> dict[int, list[int]]:
    return {edge_id: sorted(_ends(edge)) for edge_id, edge in zip(inputs.edge_ids, inputs.edges, strict=True)}


def _each_with_its_ends(expected: Result, inputs: Inputs) -> Result:
    ends_by_edge_id = _ends_by_edge_id(inputs)
    return {"bridges": [[edge_id, *ends_by_edge_id[edge_id]] for edge_id in expected["bridges"]]}


def _ends_only(expected: Result, inputs: Inputs) -> Result:
    ends_by_edge_id = _ends_by_edge_id(inputs)
    return {"bridges": [ends_by_edge_id[edge_id] for edge_id in expected["bridges"]]}


BRIDGES = Function(
    name="bridges",
    signature_of=pygraphc.bridges,
    result={"bridges": "set"},
    forms=(
        Form("by_edge_index", lambda inputs: _bridges_at(inputs.view_by_edge_index().critical_edges(), inputs)),
        Form("by_branch_id", lambda inputs: _bridges_at(inputs.view_by_branch_id().critical_edges(), inputs)),
        Form(
            "with_ends_by_edge_index",
            lambda inputs: _bridges_with_ends(inputs.view_by_edge_index().bridges_with_branch_ids()),
            _each_with_its_ends,
        ),
        Form(
            "pairs_by_edge_index",
            lambda inputs: _bridges_as_pairs(inputs.view_by_edge_index().bridges()),
            _ends_only,
        ),
        Form("graph", lambda inputs: _bridges_at(inputs.graph().critical_edges(), inputs), takes_masks=False),
        Form(
            "graph_with_ends",
            lambda inputs: _bridges_with_ends(inputs.graph().bridges_with_branch_ids()),
            _each_with_its_ends,
            takes_masks=False,
        ),
        Form(
            "graph_pairs",
            lambda inputs: _bridges_as_pairs(inputs.graph().bridges()),
            _ends_only,
            takes_masks=False,
        ),
        Form(
            "module",
            lambda inputs: _bridges_as_pairs(pygraphc.bridges(inputs.node_ids, inputs.edges)),
            _ends_only,
            takes_masks=False,
            directed=False,
        ),
    ),
)


# --- articulation_points ---


ARTICULATION_POINTS = Function(
    name="articulation_points",
    signature_of=pygraphc.articulation_points,
    result={"articulation_points": "set"},
    forms=(
        Form(
            "by_edge_index", lambda inputs: {"articulation_points": inputs.view_by_edge_index().articulation_points()}
        ),
        Form("by_branch_id", lambda inputs: {"articulation_points": inputs.view_by_branch_id().articulation_points()}),
        Form(
            "graph",
            lambda inputs: {"articulation_points": inputs.graph().articulation_points()},
            takes_masks=False,
        ),
        Form(
            "module",
            lambda inputs: {"articulation_points": pygraphc.articulation_points(inputs.node_ids, inputs.edges)},
            takes_masks=False,
            directed=False,
        ),
    ),
)


# --- biconnected_components ---


def _components_by_edge_label(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    """Each labelled edge with its ends, grouped by the label; an edge labelled -1 lies in no component."""
    members_by_label: dict[int, set[int]] = {}
    for edge_id, edge, label in zip(inputs.edge_ids, inputs.edges, graph.bcc_edge_labels(), strict=True):
        if label != -1:
            members_by_label.setdefault(label, set()).update({edge_id, *_ends(edge)})
    return {"components": list(members_by_label.values())}


BICONNECTED_COMPONENTS = Function(
    name="biconnected_components",
    signature_of=pygraphc.biconnected_components,
    result={"components": "groups"},
    forms=(
        Form("by_edge_index", lambda inputs: _components_by_edge_label(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _components_by_edge_label(inputs.view_by_branch_id(), inputs)),
        Form(
            "nodes_by_edge_index",
            lambda inputs: _components(inputs.view_by_edge_index().biconnected_components()),
            _nodes_only,
        ),
        Form("graph", lambda inputs: _components_by_edge_label(inputs.graph(), inputs), takes_masks=False),
        Form(
            "graph_nodes",
            lambda inputs: _components(inputs.graph().biconnected_components()),
            _nodes_only,
            takes_masks=False,
        ),
        Form(
            "module",
            lambda inputs: _components(pygraphc.biconnected_components(inputs.node_ids, inputs.edges)),
            _nodes_only,
            takes_masks=False,
            directed=False,
        ),
    ),
)


# --- two_edge_connected_components ---


TWO_EDGE_CONNECTED_COMPONENTS = Function(
    name="two_edge_connected_components",
    signature_of=pygraphc.two_edge_connected_components,
    result={"components": "groups"},
    forms=(
        Form("graph", lambda inputs: _components(inputs.graph().two_edge_connected_components()), takes_masks=False),
        Form(
            "module",
            lambda inputs: _components(pygraphc.two_edge_connected_components(inputs.node_ids, inputs.edges)),
            takes_masks=False,
            directed=False,
        ),
    ),
)


# --- min_cost_flow ---


def _cheapest_flow(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    flow = graph.min_cost_flow(
        inputs.values_per_edge("capacities"), inputs.values_per_edge("costs"), inputs.values_per_node("supplies")
    )
    return _flow_result(flow, inputs)


def _cheapest_flow_by_module(inputs: Inputs) -> Result:
    flow = pygraphc.min_cost_flow(
        inputs.node_ids,
        inputs.edges,
        inputs.values_per_edge("capacities"),
        inputs.values_per_edge("costs"),
        inputs.values_per_node("supplies"),
    )
    return _flow_result(flow, inputs)


def _flow_result(flow: pygraphc.MinCostFlow | None, inputs: Inputs) -> Result:
    """Whether a flow meets every supply, and if so its total cost and the units on each edge."""
    if flow is None:
        return {"feasible": False}
    return {
        "feasible": True,
        "total_cost": flow.total_cost,
        "flow": dict(zip(inputs.edge_ids, flow.edge_flows.tolist(), strict=True)),
    }


MIN_COST_FLOW = Function(
    name="min_cost_flow",
    ties="Several flows can be cheapest. Keep the result only if this graph has one.",
    signature_of=pygraphc.min_cost_flow,
    result={"feasible": "value", "total_cost": "value", "flow": "values"},
    forms=(
        Form("by_edge_index", lambda inputs: _cheapest_flow(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _cheapest_flow(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _cheapest_flow(inputs.graph(), inputs), takes_masks=False),
        Form("module", _cheapest_flow_by_module, takes_masks=False, directed=True),
    ),
)


# --- planar_embedding ---


def _faces(embedding: pygraphc.PlanarEmbedding) -> list[list[int]]:
    """The terminals along each face, read from the embedding's next terminals."""
    unvisited = {terminal for terminal, following in enumerate(embedding.next_terminal) if following >= 0}
    faces = []
    while unvisited:
        face = [unvisited.pop()]
        while (terminal := embedding.next_terminal[face[-1] ^ 1]) != face[0]:
            face.append(terminal)
        unvisited.difference_update(face)
        faces.append(face)
    return faces


def _planarity(embedding: pygraphc.PlanarEmbedding | None, inputs: Inputs) -> Result:
    """Whether the graph is planar, and if so the edges along each face of its drawing."""
    if embedding is None:
        return {"planar": False}
    return {
        "planar": True,
        "faces": [[inputs.edge_ids[terminal // 2] for terminal in face] for face in _faces(embedding)],
    }


PLANAR_EMBEDDING = Function(
    name="planar_embedding",
    ties="Several drawings can be right. Keep the faces only if this graph has one drawing, up to reflection.",
    signature_of=pygraphc.planar_embedding,
    result={"planar": "value", "faces": "groups"},
    forms=(
        Form("by_edge_index", lambda inputs: _planarity(inputs.view_by_edge_index().planar_embedding(), inputs)),
        Form("by_branch_id", lambda inputs: _planarity(inputs.view_by_branch_id().planar_embedding(), inputs)),
        Form("graph", lambda inputs: _planarity(inputs.graph().planar_embedding(), inputs), takes_masks=False),
        Form(
            "module",
            lambda inputs: _planarity(pygraphc.planar_embedding(inputs.node_ids, inputs.edges), inputs),
            takes_masks=False,
            directed=False,
        ),
    ),
)

# --- shortest_path_lengths, multi_source_shortest_path_lengths, eccentricity ---


def _lengths_on(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    arguments = inputs.arguments
    return {
        "lengths": graph.shortest_path_lengths(
            inputs.values_per_edge("weights"), arguments["source"], arguments.get("cutoff")
        )
    }


def _lengths_by_module(inputs: Inputs) -> Result:
    arguments = inputs.arguments
    weights = inputs.values_per_edge("weights")
    return {
        "lengths": pygraphc.shortest_path_lengths(
            inputs.node_ids, inputs.edges, weights, arguments["source"], arguments.get("cutoff")
        )
    }


SHORTEST_PATH_LENGTHS = Function(
    name="shortest_path_lengths",
    signature_of=pygraphc.shortest_path_lengths,
    result={"lengths": "values"},
    forms=(
        Form("by_edge_index", lambda inputs: _lengths_on(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _lengths_on(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _lengths_on(inputs.graph(), inputs), takes_masks=False),
        Form("module", _lengths_by_module, takes_masks=False, directed=False),
    ),
)


def _lengths_from_sources_on(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    arguments = inputs.arguments
    return {
        "lengths": graph.multi_source_shortest_path_lengths(
            inputs.values_per_edge("weights"), arguments["sources"], arguments.get("cutoff")
        )
    }


def _lengths_from_sources_by_module(inputs: Inputs) -> Result:
    arguments = inputs.arguments
    weights = inputs.values_per_edge("weights")
    return {
        "lengths": pygraphc.multi_source_shortest_path_lengths(
            inputs.node_ids, inputs.edges, weights, arguments["sources"], arguments.get("cutoff")
        )
    }


MULTI_SOURCE_SHORTEST_PATH_LENGTHS = Function(
    name="multi_source_shortest_path_lengths",
    signature_of=pygraphc.multi_source_shortest_path_lengths,
    result={"lengths": "values"},
    forms=(
        Form("by_edge_index", lambda inputs: _lengths_from_sources_on(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _lengths_from_sources_on(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _lengths_from_sources_on(inputs.graph(), inputs), takes_masks=False),
        Form("module", _lengths_from_sources_by_module, takes_masks=False, directed=False),
    ),
)


def _eccentricity_on(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    return {"eccentricity": graph.eccentricity(inputs.values_per_edge("weights"), inputs.arguments["source"])}


def _eccentricity_by_module(inputs: Inputs) -> Result:
    weights = inputs.values_per_edge("weights")
    return {"eccentricity": pygraphc.eccentricity(inputs.node_ids, inputs.edges, weights, inputs.arguments["source"])}


ECCENTRICITY = Function(
    name="eccentricity",
    signature_of=pygraphc.eccentricity,
    result={"eccentricity": "value"},
    forms=(
        Form("by_edge_index", lambda inputs: _eccentricity_on(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _eccentricity_on(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _eccentricity_on(inputs.graph(), inputs), takes_masks=False),
        Form("module", _eccentricity_by_module, takes_masks=False, directed=False),
    ),
)


# --- all_edge_paths ---


def _edge_paths_on(graph: Graph[int, int] | GraphView[int, int], inputs: Inputs) -> Result:
    """Each path as the ids of its edges in the order walked."""
    arguments = inputs.arguments
    paths = graph.all_edge_paths(
        arguments["source"],
        arguments["targets"],
        arguments.get("cutoff"),
        node_simple=arguments.get("node_simple", False),
        ignore_self_loops=arguments.get("ignore_self_loops", False),
    )
    return {"paths": [[inputs.edge_ids[edge_index] for edge_index in path] for path in paths]}


ALL_EDGE_PATHS = Function(
    name="all_edge_paths",
    signature_of=Graph.all_edge_paths,
    result={"paths": "sequences"},
    forms=(
        Form("by_edge_index", lambda inputs: _edge_paths_on(inputs.view_by_edge_index(), inputs)),
        Form("by_branch_id", lambda inputs: _edge_paths_on(inputs.view_by_branch_id(), inputs)),
        Form("graph", lambda inputs: _edge_paths_on(inputs.graph(), inputs), takes_masks=False),
    ),
)


# --- nodes_on_simple_paths ---


NODES_ON_SIMPLE_PATHS = Function(
    name="nodes_on_simple_paths",
    signature_of=pygraphc.nodes_on_simple_paths,
    result={"nodes": "set"},
    forms=(
        Form(
            "graph",
            lambda inputs: {
                "nodes": inputs.graph().nodes_on_simple_paths(inputs.arguments["source"], inputs.arguments["targets"])
            },
            takes_masks=False,
        ),
        Form(
            "module",
            lambda inputs: {
                "nodes": pygraphc.nodes_on_simple_paths(
                    inputs.node_ids, inputs.edges, inputs.arguments["source"], inputs.arguments["targets"]
                )
            },
            takes_masks=False,
            directed=False,
        ),
    ),
)

# --- strongly_connected_components, weakly_connected_components ---


STRONGLY_CONNECTED_COMPONENTS = Function(
    name="strongly_connected_components",
    signature_of=pygraphc.strongly_connected_components,
    result={"components": "groups"},
    forms=(
        Form("by_edge_index", lambda inputs: _components(inputs.view_by_edge_index().strongly_connected_components())),
        Form("by_branch_id", lambda inputs: _components(inputs.view_by_branch_id().strongly_connected_components())),
        Form("graph", lambda inputs: _components(inputs.graph().strongly_connected_components()), takes_masks=False),
        Form(
            "module",
            lambda inputs: _components(pygraphc.strongly_connected_components(inputs.node_ids, inputs.edges)),
            takes_masks=False,
            directed=True,
        ),
    ),
)

WEAKLY_CONNECTED_COMPONENTS = Function(
    name="weakly_connected_components",
    signature_of=pygraphc.weakly_connected_components,
    result={"components": "groups"},
    forms=(
        Form("by_edge_index", lambda inputs: _components(inputs.view_by_edge_index().weakly_connected_components())),
        Form("by_branch_id", lambda inputs: _components(inputs.view_by_branch_id().weakly_connected_components())),
        Form("graph", lambda inputs: _components(inputs.graph().weakly_connected_components()), takes_masks=False),
        Form(
            "module",
            lambda inputs: _components(pygraphc.weakly_connected_components(inputs.node_ids, inputs.edges)),
            takes_masks=False,
            directed=True,
        ),
    ),
)


# --- topological_sort, dag_longest_path ---


TOPOLOGICAL_SORT = Function(
    name="topological_sort",
    ties="Several orders can be right. Keep the result only if this graph has one.",
    signature_of=pygraphc.topological_sort,
    result={"order": "sequence"},
    forms=(
        Form("by_edge_index", lambda inputs: {"order": inputs.view_by_edge_index().topological_sort()}),
        Form("by_branch_id", lambda inputs: {"order": inputs.view_by_branch_id().topological_sort()}),
        Form("graph", lambda inputs: {"order": inputs.graph().topological_sort()}, takes_masks=False),
        Form(
            "module",
            lambda inputs: {"order": pygraphc.topological_sort(inputs.node_ids, inputs.edges)},
            takes_masks=False,
            directed=True,
        ),
    ),
)


def _weights_or_none(inputs: Inputs) -> list[Any] | None:
    """The weights in edge order, or None when the request gives none."""
    return inputs.values_per_edge("weights") if "weights" in inputs.arguments else None


DAG_LONGEST_PATH = Function(
    name="dag_longest_path",
    ties="Several paths can be longest. Keep the result only if this graph has one.",
    signature_of=pygraphc.dag_longest_path,
    result={"path": "sequence"},
    forms=(
        Form(
            "by_edge_index",
            lambda inputs: {"path": inputs.view_by_edge_index().dag_longest_path(_weights_or_none(inputs))},
        ),
        Form(
            "by_branch_id",
            lambda inputs: {"path": inputs.view_by_branch_id().dag_longest_path(_weights_or_none(inputs))},
        ),
        Form(
            "graph",
            lambda inputs: {"path": inputs.graph().dag_longest_path(_weights_or_none(inputs))},
            takes_masks=False,
        ),
        Form(
            "module",
            lambda inputs: {"path": pygraphc.dag_longest_path(inputs.node_ids, inputs.edges, _weights_or_none(inputs))},
            takes_masks=False,
            directed=True,
        ),
    ),
)


# --- cycle_basis ---


CYCLE_BASIS = Function(
    name="cycle_basis",
    ties=(
        "Several bases can be right, and a cycle is compared by its nodes only. Keep the result only if this graph has "
        "one basis and no cycle of more than three nodes."
    ),
    signature_of=pygraphc.cycle_basis,
    result={"cycles": "groups"},
    forms=(
        Form("by_edge_index", lambda inputs: {"cycles": inputs.view_by_edge_index().cycle_basis()}),
        Form("by_branch_id", lambda inputs: {"cycles": inputs.view_by_branch_id().cycle_basis()}),
        Form("graph", lambda inputs: {"cycles": inputs.graph().cycle_basis()}, takes_masks=False),
        Form(
            "module",
            lambda inputs: {"cycles": pygraphc.cycle_basis(inputs.node_ids, inputs.edges)},
            takes_masks=False,
            directed=False,
        ),
    ),
)

FUNCTION_BY_NAME = {
    function.name: function
    for function in (
        CONNECTED_COMPONENTS,
        SHORTEST_PATH,
        BRIDGES,
        ARTICULATION_POINTS,
        BICONNECTED_COMPONENTS,
        TWO_EDGE_CONNECTED_COMPONENTS,
        MIN_COST_FLOW,
        PLANAR_EMBEDDING,
        SHORTEST_PATH_LENGTHS,
        MULTI_SOURCE_SHORTEST_PATH_LENGTHS,
        ECCENTRICITY,
        ALL_EDGE_PATHS,
        NODES_ON_SIMPLE_PATHS,
        STRONGLY_CONNECTED_COMPONENTS,
        WEAKLY_CONNECTED_COMPONENTS,
        TOPOLOGICAL_SORT,
        DAG_LONGEST_PATH,
        CYCLE_BASIS,
    )
}
