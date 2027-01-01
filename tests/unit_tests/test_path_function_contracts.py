"""The path functions' answers at the edge of their contract, in every form of each function.

A weighted search needs weights of at least 0, and every search a source that is a node of the graph and not excluded.
Node ids are 10, 20, 30 and 40, and 99 is no node, so an id is never mistaken for an index.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Callable, Sequence
from functools import partial

import pytest
from path_function_forms import (
    FORMS,
    FUNCTION_FORMS,
    FUNCTION_VIEW_FORMS,
    VIEW_FORMS,
    WEIGHTED_FUNCTIONS,
    call,
    error_in_own_process,
    search_arguments,
)

from pygraphc import Graph

A, B, C, D = 10, 20, 30, 40
"""Node ids of the nodes a, b, c and d."""
Z = 99
"""A node id that no graph here has."""
AS_LIST_OR_BUFFER = pytest.mark.parametrize("as_weights", [list, partial(array, "d")], ids=["list", "buffer"])
"""Weights as a list, converted one by one, and as a float64 buffer, handed to C as is: two ways through the checks."""
AsWeights = Callable[[list[float]], Sequence[float]]
FORMS_WITH_TERMINALS = ("graph", "view")
"""The undirected forms that take an edge with three terminals; the module functions take two-terminal edges only."""
AT_LEAST_0 = "a path search needs weights of at least 0"


# ── negative and NaN weights ──


@AS_LIST_OR_BUFFER
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("function_name", WEIGHTED_FUNCTIONS)
def test_a_negative_weight_is_refused(function_name: str, form: str, as_weights: AsWeights) -> None:
    """Dijkstra settles a node for good, which a negative edge makes wrong.

    Undirected, the lengths used to run forever, each end lowering the other's distance; directed, the answers were
    wrong. So the call runs in a process of its own.
    """
    # --- Input ---
    # a - b at weight -1
    weights = as_weights([-1.0])

    # --- Assert ---
    message = error_in_own_process(
        function_name, form, [A, B], [(A, B)], *search_arguments(function_name, weights, A, B)
    )
    assert message == f"edge 0 has the weight -1; {AT_LEAST_0}"


@AS_LIST_OR_BUFFER
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("function_name", WEIGHTED_FUNCTIONS)
def test_a_nan_weight_is_refused(function_name: str, form: str, as_weights: AsWeights) -> None:
    """NaN is no distance: every comparison with it is false, so such an edge used to vanish without a word."""
    # --- Input ---
    # a - b at weight NaN
    weights = as_weights([math.nan])

    # --- Assert ---
    with pytest.raises(ValueError, match=f"^edge 0 has the weight nan; {AT_LEAST_0}$"):
        call(function_name, form, [A, B], [(A, B)], *search_arguments(function_name, weights, A, B))


@AS_LIST_OR_BUFFER
def test_the_first_refused_weight_is_named(as_weights: AsWeights) -> None:
    """e1 is the first edge below 0, and minus infinity is below 0 as well; e2 comes later, so it is not named."""
    # --- Input ---
    # a - b - c - d at weights 1, minus infinity, -1
    weights = as_weights([1.0, -math.inf, -1.0])

    # --- Assert ---
    message = error_in_own_process("shortest_path_lengths", "graph", [A, B, C, D], [(A, B), (B, C), (C, D)], weights, A)
    assert message == f"edge 1 has the weight -inf; {AT_LEAST_0}"


@pytest.mark.parametrize("form", FORMS)
def test_a_path_from_a_node_to_itself_checks_the_weights_too(form: str) -> None:
    """The answer [a] needs no weight, but weights that no search may take are refused whatever the two nodes."""
    # --- Input ---
    # a - b at weight -1, a path from a to a

    # --- Assert ---
    with pytest.raises(ValueError, match="^edge 0 has the weight -1;"):
        call("shortest_path", form, [A, B], [(A, B)], [-1.0], A, A)


@pytest.mark.parametrize("form", FORMS)
def test_minus_zero_and_infinity_are_weights_of_at_least_0(form: str) -> None:
    """-0.0 equals 0, so a - b costs nothing; an edge at infinity is allowed and leads nowhere, as before the checks."""
    # --- Input ---
    # a - b at weight -0.0, b - c at weight infinity
    node_ids, edges, weights = [A, B, C], [(A, B), (B, C)], [-0.0, math.inf]

    # --- Assert ---
    assert call("shortest_path", form, node_ids, edges, weights, A, B) == [A, B]
    assert call("shortest_path", form, node_ids, edges, weights, A, C) == []
    assert call("shortest_path_lengths", form, node_ids, edges, weights, A) == {A: 0.0, B: 0.0}


@AS_LIST_OR_BUFFER
@pytest.mark.parametrize("form", FORMS_WITH_TERMINALS)
@pytest.mark.parametrize("function_name", WEIGHTED_FUNCTIONS)
def test_a_nan_terminal_weight_is_refused(function_name: str, form: str, as_weights: AsWeights) -> None:
    """A negative terminal weight stays allowed as long as every pass costs at least 0 (README edge case 19); NaN
    is no number to sum."""
    # --- Input ---
    # one edge with the terminals a, b and c at weights 1, NaN and 1
    weights = as_weights([1.0, math.nan, 1.0])

    # --- Assert ---
    with pytest.raises(ValueError, match="^terminal 1 has the weight nan; a path search needs numbers as weights$"):
        call(function_name, form, [A, B, C], [(A, B, C)], *search_arguments(function_name, weights, A, C))


def test_dag_longest_path_still_takes_a_negative_weight() -> None:
    """A longest path in a DAG has no settled nodes to break; the longest path is a alone at 0, not a -> b at -1."""
    # --- Input ---
    # a -> b at weight -1
    graph = Graph([A, B], [(A, B)], directed=True)

    # --- Assert ---
    assert graph.dag_longest_path([-1.0]) == [A]


# ── unknown and excluded sources ──


@pytest.mark.parametrize(("function_name", "form"), FUNCTION_FORMS)
def test_an_unknown_source_is_refused(function_name: str, form: str) -> None:
    """bfs and all_edge_paths always refused one; the others answered as if z had no neighbours.

    The texts are those bfs has.
    """
    # --- Input ---
    # the lone node a; the search starts at z, which is no node
    arguments = search_arguments(function_name, [], Z, A)

    # --- Assert ---
    with pytest.raises(ValueError, match="^source not in node_ids$"):
        call(function_name, form, [A], [], *arguments)


@pytest.mark.parametrize(("function_name", "form"), FUNCTION_FORMS)
def test_an_unknown_source_on_a_graph_without_nodes_is_refused(function_name: str, form: str) -> None:
    """On a graph without nodes the index map is empty; bfs looked into it anyway and crashed, so the call runs in a
    process of its own."""
    # --- Input ---
    # no nodes; the search starts at z
    arguments = search_arguments(function_name, [], Z, Z)

    # --- Assert ---
    assert error_in_own_process(function_name, form, [], [], *arguments) == "source not in node_ids"


@pytest.mark.parametrize("form", FORMS)
def test_any_unknown_source_of_several_is_refused(form: str) -> None:
    """A source that is no node is a mistake of the caller, whether it comes alone or next to a known one."""
    # --- Input ---
    # the lone node a; the search starts at a and z

    # --- Assert ---
    with pytest.raises(ValueError, match="^source not in node_ids$"):
        call("multi_source_shortest_path_lengths", form, [A], [], [], [A, Z])


@pytest.mark.parametrize(("function_name", "form"), FUNCTION_VIEW_FORMS)
def test_an_excluded_source_is_refused(function_name: str, form: str) -> None:
    """The view has no node a, as if it were unknown; the weighted searches used to answer with no path or {}."""
    # --- Input ---
    # a - b with a excluded; the search starts at a, towards b
    arguments = search_arguments(function_name, [1.0], A, B)

    # --- Assert ---
    with pytest.raises(ValueError, match="^source node is excluded by node mask$"):
        call(function_name, form, [A, B], [(A, B)], *arguments, excluded_nodes=[A])


@pytest.mark.parametrize("form", VIEW_FORMS)
def test_a_path_from_an_excluded_node_to_itself_is_refused(form: str) -> None:
    """The shortcut for a path from a node to itself used to run before the node mask was read, and answered [a]."""
    # --- Input ---
    # the lone node a, excluded; a path from a to a

    # --- Assert ---
    with pytest.raises(ValueError, match="^source node is excluded by node mask$"):
        call("shortest_path", form, [A], [], [], A, A, excluded_nodes=[A])


@pytest.mark.parametrize("form", VIEW_FORMS)
def test_any_excluded_source_of_several_is_refused(form: str) -> None:
    """An excluded source used to be skipped quietly next to a kept one; it is refused as when it comes alone."""
    # --- Input ---
    # a - b with a excluded; the search starts at b and a

    # --- Assert ---
    with pytest.raises(ValueError, match="^source node is excluded by node mask$"):
        call("multi_source_shortest_path_lengths", form, [A, B], [(A, B)], [1.0], [B, A], excluded_nodes=[A])


# ── a graph without edges ──

LENGTHS_FUNCTIONS = ("shortest_path_lengths", "multi_source_shortest_path_lengths")
"""The functions that give the distance of every reached node."""
DISTANCE_FUNCTIONS = (*LENGTHS_FUNCTIONS, "eccentricity")
"""The lengths and eccentricity, the largest of them: the functions that search from a source to every node."""


@pytest.mark.parametrize("form", FORMS)
def test_bfs_on_a_graph_without_edges_visits_the_source(form: str) -> None:
    """A search visits its source first, with or without edges; Graph and GraphView used to return []."""
    # --- Input ---
    # the lone node a

    # --- Assert ---
    assert call("bfs", form, [A], [], A) == [A]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("function_name", LENGTHS_FUNCTIONS)
def test_the_lengths_on_a_graph_without_edges_hold_the_source_at_0(function_name: str, form: str) -> None:
    """The source is at distance 0 from itself, as on a graph whose edges lead elsewhere; the lengths used to be {}."""
    # --- Input ---
    # the lone node a

    # --- Assert ---
    assert call(function_name, form, [A], [], *search_arguments(function_name, [], A, A)) == {A: 0.0}


@pytest.mark.parametrize("form", FORMS)
def test_several_sources_without_edges_are_each_at_0(form: str) -> None:
    """Each source is at 0 and nothing else is reached; the order of the sources does not matter."""
    # --- Input ---
    # the nodes a and b without an edge; the search starts at b and a

    # --- Assert ---
    assert call("multi_source_shortest_path_lengths", form, [A, B], [], [], [B, A]) == {A: 0.0, B: 0.0}


@pytest.mark.parametrize("form", VIEW_FORMS)
@pytest.mark.parametrize("function_name", DISTANCE_FUNCTIONS)
def test_an_excluded_source_on_a_graph_without_edges_is_refused(function_name: str, form: str) -> None:
    """Without edges the lengths used to return before they read the node mask, so the exclusion went unseen."""
    # --- Input ---
    # the lone node a, excluded; the search starts at a

    # --- Assert ---
    with pytest.raises(ValueError, match="^source node is excluded by node mask$"):
        call(function_name, form, [A], [], *search_arguments(function_name, [], A, A), excluded_nodes=[A])
