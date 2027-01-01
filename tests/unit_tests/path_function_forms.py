"""Every public form of the path functions, so that a test can run one contract through all of them.

A form is where a function is called: the module function (undirected only), a `Graph`, or a `GraphView` of it,
the last two undirected or directed. `all_edge_paths` has no module form; `nodes_on_simple_paths` has neither a view
form nor a directed one.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from collections.abc import Collection, Sequence
from pathlib import Path

import pygraphc
from pygraphc import Graph

FORMS = ("module", "graph", "view", "directed graph", "directed view")
WEIGHTED_FUNCTIONS = ("shortest_path", "shortest_path_lengths", "multi_source_shortest_path_lengths", "eccentricity")
FORMS_BY_FUNCTION = {
    **dict.fromkeys(WEIGHTED_FUNCTIONS, FORMS),
    "bfs": FORMS,
    "all_edge_paths": FORMS[1:],
    "nodes_on_simple_paths": ("module", "graph"),
}
FUNCTION_FORMS = [(function_name, form) for function_name, forms in FORMS_BY_FUNCTION.items() for form in forms]
VIEW_FORMS = tuple(form for form in FORMS if form.endswith("view"))
FUNCTION_VIEW_FORMS = [(function_name, form) for function_name, form in FUNCTION_FORMS if form in VIEW_FORMS]
SECONDS_BEFORE_A_SEARCH_COUNTS_AS_ENDLESS = 10


def call(
    function_name: str,
    form: str,
    node_ids: Sequence[int],
    edges: Sequence[tuple[int, ...]],
    *arguments: object,
    excluded_nodes: Collection[int] = (),
) -> object:
    """Call one form of a path function on the graph; the arguments are those after the graph.

    The view forms exclude `excluded_nodes`; the other forms take none.
    """
    if form == "module":
        return getattr(pygraphc, function_name)(node_ids, edges, *arguments)
    graph = Graph(node_ids, edges, directed=form.startswith("directed"))  # type: ignore[type-var]  # the annotation of edges knows no multi-terminal edges
    host = graph.without_nodes(excluded_nodes) if form.endswith("view") else graph
    return getattr(host, function_name)(*arguments)


def search_arguments(function_name: str, weights: object, source: int, target: int) -> tuple[object, ...]:
    """The arguments after the graph that search from source, to target where the function takes one."""
    leading = (weights,) if function_name in WEIGHTED_FUNCTIONS else ()
    if function_name == "shortest_path":
        return (*leading, source, target)
    if function_name == "multi_source_shortest_path_lengths":
        return (*leading, [source])
    if function_name in {"all_edge_paths", "nodes_on_simple_paths"}:
        return (source, [target])
    return (*leading, source)


def error_in_own_process(function_name: str, form: str, node_ids: Sequence[int], *arguments: object) -> str:
    """The ValueError message of a `call`, run in a process of its own.

    A search that never ends or a crash then fails the one test instead of hanging or ending the suite.
    """
    completed = subprocess.run(
        [sys.executable, "-c", "import path_function_forms; path_function_forms.print_error_of_pickled_call()"],
        input=pickle.dumps((function_name, form, node_ids, *arguments)),
        capture_output=True,
        cwd=Path(__file__).parent,
        timeout=SECONDS_BEFORE_A_SEARCH_COUNTS_AS_ENDLESS,
        check=False,
    )
    if completed.returncode != 0:
        return f"exit code {completed.returncode}: {completed.stderr.decode()}"
    return completed.stdout.decode().strip()


def print_error_of_pickled_call() -> None:
    """Run the `call` pickled on stdin and print its ValueError message, or that it raised none."""
    try:
        call(*pickle.load(sys.stdin.buffer))
    except ValueError as error:
        sys.stdout.write(f"{error}\n")
    else:
        sys.stdout.write("no error\n")
