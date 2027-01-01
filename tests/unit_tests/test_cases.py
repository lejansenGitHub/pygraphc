"""Runs every case of `tests/cases/` through every form of its function, as written and with every id shifted.

A case names a function of the kit, a graph of `tests/graphs/` and the expected result; the adapter in `tests/kit/`
runs it. The shifted run adds 1000 to every id, so node ids, edge ids and indices never meet and code that returns one
where another is due fails. A case whose kept edge has an excluded end depends on multi-terminal edge cases 1 and 2 of
the README and carries the marker `multi_terminal_edge_case`.
"""

from __future__ import annotations

import builtins

import pytest
from adapter import CASES, agrees, inputs_of, normalised, read_case, renamed

SHIFT = 1000
CASE_NAMES = [path.stem for path in sorted(CASES.glob("*.yaml"))]


def _marks(case_name: str) -> list[pytest.MarkDecorator]:
    _, inputs = inputs_of(read_case(case_name))
    return [pytest.mark.multi_terminal_edge_case] if inputs.has_kept_edge_at_an_excluded_node() else []


def _runs() -> list[object]:
    """One run per case, form taking the case's inputs, and id shift."""
    runs: list[object] = []
    for case_name in CASE_NAMES:
        function, inputs = inputs_of(read_case(case_name))
        runs.extend(
            pytest.param(case_name, form.name, shift, marks=_marks(case_name))
            for form in function.forms
            if form.takes(inputs)
            for shift in (0, SHIFT)
        )
    return runs


@pytest.mark.parametrize(("case_name", "form_name", "shift"), _runs())
def test_case(case_name: str, form_name: str, shift: int) -> None:
    """The form yields its part of the expected result, or raises the expected error."""
    # --- Input ---
    case = renamed(read_case(case_name), lambda node_or_edge_id: node_or_edge_id + shift)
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
