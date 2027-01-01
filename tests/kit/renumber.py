"""Renumbers ids of a graph, in its file and in every case on it, and writes graph and case files in their one form.

`renumber.py <graph> <old>=<new> ...`. Which numbers of a case are ids comes from the adapter's kinds. A purpose
writes ids in digits and counts in words, so there every number in digits is an id; a graph's description names no
ids.
"""

from __future__ import annotations

import re
import sys
import textwrap
from typing import Any

import yaml
from adapter import CASES, GRAPHS, renamed, renamed_graph

PURPOSE_WIDTH = 118


def _flow(value: Any) -> str:
    """A value on one line in YAML's flow style."""
    text: str = yaml.safe_dump(value, default_flow_style=True, width=10_000, sort_keys=False)
    return text.removesuffix("\n").removesuffix("\n...").strip()


def graph_text(graph: dict[str, Any]) -> str:
    """A graph file: description, directed, then one line per node and per edge."""
    lines = [f"description: {_flow(graph['description'])}", f"directed: {_flow(bool(graph.get('directed')))}"]
    for key in ("nodes", "edges"):
        elements = graph[key]
        lines.append(f"{key}:" + ("" if elements else " []"))
        lines.extend(f"  - {_flow(element)}" for element in elements)
    return "\n".join(lines) + "\n"


def case_text(case: dict[str, Any]) -> str:
    """A case file: function, graph by name, purpose as a folded paragraph, then one line per argument and part."""
    lines = [f"function: {case['function']}", f"graph: {case['graph']}", "purpose: >-"]
    lines.extend(textwrap.wrap(case["purpose"], PURPOSE_WIDTH, initial_indent="  ", subsequent_indent="  "))
    for key in ("arguments", "expected"):
        if case.get(key):
            lines.append(f"{key}:")
            lines.extend(f"  {name}: {_flow(value)}" for name, value in case[key].items())
    return "\n".join(lines) + "\n"


def _renamed_text(text: str, mapping: dict[int, int]) -> str:
    return re.sub(r"\b\d+\b", lambda number: str(mapping.get(int(number.group()), number.group())), text)


def renumber(graph_name: str, mapping: dict[int, int]) -> None:
    """Rewrites the graph and its cases with every id in `mapping` replaced."""
    graph_path = GRAPHS / f"{graph_name}.yaml"
    graph = yaml.safe_load(graph_path.read_text())
    for case_path in sorted(CASES.glob("*.yaml")):
        case = yaml.safe_load(case_path.read_text())
        if case["graph"] != graph_name:
            continue
        request = renamed({**case, "graph": graph}, lambda old: mapping.get(old, old))
        case_path.write_text(
            case_text({**request, "graph": graph_name, "purpose": _renamed_text(case["purpose"], mapping)}),
        )
    graph_path.write_text(graph_text(renamed_graph(graph, lambda old: mapping.get(old, old))))


if __name__ == "__main__":
    renumber(sys.argv[1], {int(old): int(new) for old, new in (pair.split("=") for pair in sys.argv[2:])})
