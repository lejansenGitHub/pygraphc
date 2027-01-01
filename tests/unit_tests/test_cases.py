"""Runs every case of `tests/cases/` through every form of its function: as written, renumbered and relisted.

A case names a function of the kit, a graph of `tests/graphs/` and the expected result; the adapter in `tests/kit/`
runs it. Neither the ids nor the order of the lists nor the order of an undirected edge's ends may change a result.
The renumbered run gives every id a new number beyond all indices, in reverse order, so code that returns an index for
an id or sorts by id fails. The relisted runs turn the lists until each node and each edge has come first, so code
that depends on where it starts fails. The run with swapped ends names every undirected edge from its other end, so
code that follows an edge one way only fails. A case whose kept edge has an excluded end depends on multi-terminal
edge cases 1 and 2 of the README and carries the marker `multi_terminal_edge_case`.
"""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any

import pytest
from adapter import CASES, agrees, inputs_of, normalised, read_case, renamed

CASE_NAMES = [path.stem for path in sorted(CASES.glob("*.yaml"))]


def _marks(case_name: str) -> list[pytest.MarkDecorator]:
    _, inputs = inputs_of(read_case(case_name))
    return [pytest.mark.multi_terminal_edge_case] if inputs.has_kept_edge_at_an_excluded_node() else []


def _renumbered(case: dict[str, Any]) -> dict[str, Any]:
    return renamed(case, lambda node_or_edge_id: 2000 - node_or_edge_id)


def _ends_swapped(edge: dict[str, Any]) -> dict[str, Any]:
    return {**edge, "terminals": edge["terminals"][::-1]}


def _turned(elements: Sequence[Any], turns: int) -> list[Any]:
    """The elements from the one at `turns` on, then those before it."""
    start = turns % max(len(elements), 1)
    return [*elements[start:], *elements[:start]]


def _runs() -> list[object]:
    """One run per case, form taking the case's inputs, and variant of the case."""
    runs: list[object] = []
    for case_name in CASE_NAMES:
        case = read_case(case_name)
        function, inputs = inputs_of(case)
        graph = case["graph"]
        variants = {"as_written": case, "renumbered": _renumbered(case)}
        if graph["edges"] and not graph["directed"]:
            variants["ends_swapped"] = {
                **case,
                "graph": {**graph, "edges": [_ends_swapped(edge) for edge in graph["edges"]]},
            }
        for turns in range(1, max(len(graph["nodes"]), len(graph["edges"]))):
            lists = {key: _turned(graph[key], turns) for key in ("nodes", "edges")}
            variants[f"relisted_{turns}"] = {**case, "graph": {**graph, **lists}}
        runs.extend(
            pytest.param(variant, form.name, id=f"{case_name}-{form.name}-{variant_name}", marks=_marks(case_name))
            for form in function.forms
            if form.takes(inputs)
            for variant_name, variant in variants.items()
        )
    return runs


@pytest.mark.parametrize(("case", "form_name"), _runs())
def test_case(case: dict[str, Any], form_name: str) -> None:
    """The form yields its part of the expected result, or raises the expected error."""
    # --- Input ---
    function, inputs = inputs_of(case)
    form = next(form for form in function.forms if form.name == form_name)
    expected = case["expected"]

    # --- Execution and assert ---
    if "error" in expected:
        with pytest.raises(getattr(builtins, expected["error"])):
            form.call(inputs)
        return
    actual = form.call(inputs)
    seen = form.sees(expected, inputs)
    assert agrees(function, seen, actual, inputs), (
        f"expected {normalised(function, seen)}, got {normalised(function, actual)}"
    )
