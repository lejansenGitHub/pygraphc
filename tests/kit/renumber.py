"""Renumbers ids of a graph, in its file and in every case on it.

`renumber.py <graph> <old>=<new> ...`. Which numbers of a case are ids comes from the adapter's kinds. A purpose
writes ids in digits and counts in words, so there every number in digits is an id; a graph's description names no
ids.
"""

from __future__ import annotations

import re
import sys

import yaml
from adapter import CASES, GRAPHS, case_text, graph_text, renamed, renamed_graph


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
