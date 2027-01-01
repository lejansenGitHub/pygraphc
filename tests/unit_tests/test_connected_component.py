"""Tests for ``connected_component``, the single-component accessor on ``Graph`` and ``GraphView``.

The accessor is checked against the ``connected_components`` generator on
random multigraphs and masked views, and for its errors and the byte layout of
its labels. The cases of the kit (``tests/cases/connected-components-*.yaml``) ask
it for every node, a graph of one node and both of its strategies among them.
"""

import random
import sys

import pytest
from adapter import read_case

import pygraphc
from pygraphc import Graph

SEED = 20260911
PROPERTY_TRIALS = 300


def random_graph(rng: random.Random, node_count: int, edge_count: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Node ids in random order and edges with self-loops and parallel edges."""
    nodes = rng.sample(range(1000), node_count)
    edges: list[tuple[int, int]] = []
    for _ in range(edge_count):
        from_node = rng.choice(nodes)
        roll = rng.random()
        if roll < 0.08:
            to_node = from_node
        elif roll < 0.25 and edges:
            from_node, to_node = edges[rng.randrange(len(edges))]
        else:
            to_node = rng.choice(nodes)
        edges.append((from_node, to_node))
    return nodes, edges


def random_view(rng: random.Random, nodes: list[int], edges: list[tuple[int, int]]):
    """The parsed graph, or a view of it with random excluded edges and nodes."""
    graph = Graph(nodes, edges)
    excluded_edges = [index for index in range(len(edges)) if rng.random() < 0.2]
    excluded_nodes = [node_id for node_id in nodes if rng.random() < 0.1]
    if not excluded_edges and not excluded_nodes:
        return graph
    return graph.without_edges(excluded_edges).without_nodes(excluded_nodes)


def test_connected_component_rejects_an_unknown_node_and_the_empty_graph():
    """A node that is not in the graph has no component, so the answer is an error, not an empty set."""
    # --- Assert ---
    with pytest.raises(ValueError, match="node 99 is not in the graph"):
        Graph([1, 2], [(1, 2)]).connected_component(99)
    with pytest.raises(ValueError, match="node 0 is not in the graph"):
        Graph([], []).connected_component(0)


def test_connected_component_rejects_an_excluded_node():
    """An excluded node is in the graph but in no component of the view, so the answer is an error too."""
    # --- Assert ---
    with pytest.raises(ValueError, match="node 2 is excluded from this view"):
        Graph([1, 2], [(1, 2)]).without_nodes([2]).connected_component(2)


def test_connected_component_rejects_a_directed_graph():
    """Like ``connected_components``, the accessor is undirected only."""
    # --- Assert ---
    with pytest.raises(TypeError, match="connected_component is not defined for directed graphs"):
        Graph([0, 1], [(0, 1)], directed=True).connected_component(0)


def test_connected_component_agrees_with_connected_components_on_random_multigraphs():
    """The accessor must name exactly the component the generator puts the node in,
    for every node of every graph and masked view."""
    rng = random.Random(SEED)
    for _ in range(PROPERTY_TRIALS):
        # --- Input ---
        nodes, edges = random_graph(rng, rng.randrange(1, 12), rng.randrange(0, 20))
        view = random_view(rng, nodes, edges)

        # --- Execute ---
        components = list(view.connected_components())
        component_of = {node_id: component for component in components for node_id in component}

        # --- Assert ---
        for node_id in nodes:
            if node_id in component_of:
                assert view.connected_component(node_id) == component_of[node_id]
            else:
                with pytest.raises(ValueError, match="excluded from this view"):
                    view.connected_component(node_id)


def test_connected_component_skips_hits_that_straddle_two_neighbouring_labels():
    """A label whose four bytes also occur across two neighbours must not add a member, nor hide the next one.

    Node 255 is labelled 255 (``ff 00 00 00`` on a little-endian machine) and node 256, joined to node 0, is labelled
    0, so four zero bytes sit at an offset that is not a multiple of four. 257 nodes is the least to get there: a
    label straddles into zero bytes only after a label whose low byte is zero and the others not, and the first such
    index is 256. The scan must skip the straddling hit and still find node 256 right after it. A drawing of 257 nodes
    shows nothing, so this stays code.
    """
    # --- Input ---
    graph = Graph(list(range(257)), [(0, 256)])

    # --- Execute ---
    labels = graph.component_labels().cast("B").tobytes()
    zero_label = (0).to_bytes(4, sys.byteorder, signed=True)
    straddling_hits = sum(
        1 for position in range(len(labels) - 3) if position % 4 and labels[position : position + 4] == zero_label
    )

    # --- Assert ---
    assert straddling_hits > 0
    assert graph.connected_component(0) == {0, 256}
    assert graph.connected_component(256) == {0, 256}


def test_both_strategies_case_still_reaches_both_strategies() -> None:
    """The case for the two strategies of `connected_component` still has one component collected by each.

    Which strategy collects a component hangs on `_LARGE_COMPONENT_SHARE`; if it changes, the case would stay green
    while no longer reaching the scan of several members, so this fails instead and names the case to redraw.
    """
    # --- Input ---
    case = read_case("connected-components-both-strategies")
    node_ids = {node["id"] for node in case["graph"]["nodes"]}
    most_scanned = len(node_ids) // pygraphc._LARGE_COMPONENT_SHARE

    # --- Execution ---
    sizes = sorted(len(set(group) & node_ids) for group in case["expected"]["components"])

    # --- Assert ---
    assert any(size > most_scanned for size in sizes), "no component is collected by the label pass"
    assert any(1 < size <= most_scanned for size in sizes), "no component of several members is scanned"
