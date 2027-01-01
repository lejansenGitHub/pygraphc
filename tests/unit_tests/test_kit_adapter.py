"""Tests for the kit's adapter and renumbering: the JSON of `list` and `run`, the limits, and files rewritten by id."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import renumber
import yaml
from adapter import CASES, GRAPHS, case_text, graph_text, listing, read_case

ADAPTER = Path(__file__).parents[1] / "kit" / "adapter.py"


def _answer(command: str, request: dict[str, Any] | None = None) -> dict[str, Any]:
    """The adapter's answer as a caller outside gets it: its own process, JSON in and out."""
    completed = subprocess.run(
        [sys.executable, str(ADAPTER), command],
        input=json.dumps(request) if request is not None else "",
        capture_output=True,
        text=True,
        check=True,
    )
    answer: dict[str, Any] = json.loads(completed.stdout)
    return answer


def _triangle() -> dict[str, Any]:
    return yaml.safe_load((GRAPHS / "triangle.yaml").read_text())


def test_listing_gives_every_input_a_kind_and_every_result_part_a_kind() -> None:
    """`list` names each function with the kind of each input and of each result part."""
    # --- Execution ---
    answer = _answer("list")

    # --- Assert ---
    assert answer == json.loads(json.dumps(listing()))
    connected_components = next(
        function for function in answer["functions"] if function["name"] == "connected_components"
    )
    assert {entry["name"]: entry["kind"] for entry in connected_components["inputs"]} == {
        "node_ids": "graph",
        "edges_or_src": "graph",
        "dst": "graph",
        "excluded_nodes": "nodes",
        "excluded_edges": "edges",
    }
    assert connected_components["result"] == {"components": "groups"}
    assert connected_components["check"] is None
    assert connected_components["ties"] is None
    shortest_path = next(function for function in answer["functions"] if function["name"] == "shortest_path")
    assert {entry["name"]: entry["kind"] for entry in shortest_path["inputs"]} == {
        "node_ids": "graph",
        "edges": "graph",
        "weights": "value_per_edge",
        "source": "node",
        "target": "node",
        "excluded_nodes": "nodes",
        "excluded_edges": "edges",
    }
    assert shortest_path["result"] == {"path": "sequence"}
    assert shortest_path["check"]
    assert shortest_path["ties"] is None
    topological_sort = next(function for function in answer["functions"] if function["name"] == "topological_sort")
    assert topological_sort["ties"] == "Several orders can be right. Keep the result only if this graph has one."
    all_edge_paths = next(function for function in answer["functions"] if function["name"] == "all_edge_paths")
    assert {entry["name"]: entry["kind"] for entry in all_edge_paths["inputs"]} == {
        "source": "node",
        "targets": "nodes",
        "cutoff": "number",
        "node_simple": "flag",
        "ignore_self_loops": "flag",
        "excluded_nodes": "nodes",
        "excluded_edges": "edges",
    }
    assert all_edge_paths["result"] == {"paths": "sequences"}


def test_run_answers_a_json_request_with_its_result() -> None:
    """A request as JSON, its map keys strings, gets the result."""
    # --- Input ---
    request = json.loads(json.dumps(read_case("shortest-path-detour")))

    # --- Execution ---
    answer = _answer("run", request)

    # --- Assert ---
    assert answer == {"result": {"path": [1, 2, 3]}}


def test_run_answers_with_the_result() -> None:
    """A request gets the result of the function, and nothing else."""
    # --- Execution ---
    answer = _answer("run", read_case("connected-components-parallel-edges"))

    # --- Assert ---
    assert answer == {"result": {"components": [[1, 2, 101, 102]]}}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"function": "spanning_tree"}, "spanning_tree is not a function of the kit"),
        ({"arguments": {"cutoff": 1}}, "connected_components takes no argument ['cutoff']"),
        ({"function": "shortest_path", "arguments": {}}, "shortest_path needs ['weights', 'source', 'target']"),
        ({"graph": {"nodes": [{"id": 1}], "edges": [{"id": 1, "terminals": [1, 1]}]}}, "an id names more than one"),
        (
            {"function": "shortest_path", "arguments": {"source": 1, "target": 1, "weights": {}}, "graph": _triangle()},
            "weights has no value for the edges [101, 102, 103]",
        ),
        (
            {
                "function": "min_cost_flow",
                "arguments": {
                    "capacities": {101: 1, 102: 1, 103: 1},
                    "costs": {101: 1, 102: 1, 103: 1},
                    "supplies": {},
                },
                "graph": _triangle(),
            },
            "supplies has no value for the nodes [1, 2, 3]",
        ),
        (
            {"function": "two_edge_connected_components", "arguments": {"excluded_nodes": [1]}},
            "two_edge_connected_components takes no argument ['excluded_nodes']",
        ),
    ],
    ids=[
        "unknown-function",
        "unknown-argument",
        "missing-argument",
        "repeated-id",
        "edges-without-a-value",
        "nodes-without-a-value",
        "mask-where-no-form-takes-one",
    ],
)
def test_run_refuses_a_request_it_cannot_take(change: dict[str, Any], message: str) -> None:
    """A request the kit cannot take is answered with a `ValueError` that says why."""
    # --- Input ---
    request = {**read_case("connected-components-single-node"), **change}

    # --- Execution ---
    answer = _answer("run", request)

    # --- Assert ---
    assert answer["error"]["type"] == "ValueError"
    assert answer["error"]["message"].startswith(message)


def test_run_refuses_a_graph_beyond_the_limits() -> None:
    """A graph of more than thirty nodes is not run."""
    # --- Input ---
    graph = {"nodes": [{"id": node_id} for node_id in range(1, 32)], "edges": []}
    request = {"function": "connected_components", "graph": graph, "arguments": {}}

    # --- Execution ---
    answer = _answer("run", request)

    # --- Assert ---
    assert answer == {
        "error": {"type": "ValueError", "message": "a graph of the kit has at most 30 nodes and 60 edges"}
    }


def test_renumber_rewrites_the_graph_and_its_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Swapping two node ids rewrites the graph, the case's arguments, expected result and purpose, nothing else."""
    # --- Input ---
    (tmp_path / "graphs").mkdir()
    (tmp_path / "cases").mkdir()
    (tmp_path / "graphs" / "path-of-three.yaml").write_text((GRAPHS / "path-of-three.yaml").read_text())
    case = {
        "function": "connected_components",
        "graph": "path-of-three",
        "purpose": "2 is excluded, so 1 and 3 fall apart; three nodes, 101 and 102 stay collected.",
        "arguments": {"excluded_nodes": [2]},
        "expected": {"components": [[1, 101], [3, 102]]},
    }
    (tmp_path / "cases" / "excluded-middle.yaml").write_text(case_text(case))
    monkeypatch.setattr(renumber, "GRAPHS", tmp_path / "graphs")
    monkeypatch.setattr(renumber, "CASES", tmp_path / "cases")

    # --- Execution ---
    renumber.renumber("path-of-three", {1: 2, 2: 1})

    # --- Assert ---
    graph = yaml.safe_load((tmp_path / "graphs" / "path-of-three.yaml").read_text())
    assert [node["id"] for node in graph["nodes"]] == [2, 1, 3]
    assert [edge["terminals"] for edge in graph["edges"]] == [[2, 1], [1, 3]]
    assert yaml.safe_load((tmp_path / "cases" / "excluded-middle.yaml").read_text()) == {
        **case,
        "purpose": "1 is excluded, so 2 and 3 fall apart; three nodes, 101 and 102 stay collected.",
        "arguments": {"excluded_nodes": [1]},
        "expected": {"components": [[2, 101], [3, 102]]},
    }


def test_graph_and_case_files_are_in_their_one_form() -> None:
    """Every graph and case file reads back to the same text from the writer, so rewriting changes no layout."""
    # --- Input ---
    graph_paths = sorted(GRAPHS.glob("*.yaml"))
    case_paths = sorted(CASES.glob("*.yaml"))

    # --- Execution ---
    rewritten = {path.name: graph_text(yaml.safe_load(path.read_text())) for path in graph_paths} | {
        path.name: case_text(yaml.safe_load(path.read_text())) for path in case_paths
    }

    # --- Assert ---
    assert rewritten == {path.name: path.read_text() for path in graph_paths + case_paths}


def test_files_writes_graphs_and_cases_as_their_files() -> None:
    """A graph and a case as JSON, map keys as strings, come back as the text of their files."""
    # --- Input ---
    graph = yaml.safe_load((GRAPHS / "triangle.yaml").read_text())
    case = yaml.safe_load((CASES / "shortest-path-detour.yaml").read_text())
    request = json.loads(json.dumps({"graphs": {"triangle": graph}, "cases": {"shortest-path-detour": case}}))

    # --- Execution ---
    answer = _answer("files", request)

    # --- Assert ---
    assert answer == {
        "graphs": {"triangle": (GRAPHS / "triangle.yaml").read_text()},
        "cases": {"shortest-path-detour": (CASES / "shortest-path-detour.yaml").read_text()},
    }


def test_files_refuses_a_case_of_an_unknown_function() -> None:
    """A case whose function the kit does not know is answered with a `ValueError`."""
    # --- Input ---
    case = {"function": "spanning_tree", "graph": "triangle", "purpose": "Unknown.", "expected": {}}

    # --- Execution ---
    answer = _answer("files", {"cases": {"spanning-tree": case}})

    # --- Assert ---
    assert answer == {"error": {"type": "ValueError", "message": "spanning_tree is not a function of the kit"}}


def test_graph_text_writes_whole_numbers_without_fraction_and_leaves_out_empty_fields() -> None:
    """Positions as 1.0 are written as 1, a position of null is left out, other numbers stay as they are."""
    # --- Input ---
    graph = {
        "description": "Two nodes joined by one edge.",
        "directed": False,
        "nodes": [{"id": 1, "x": 0.0, "y": 1.5}, {"id": 2, "x": 2.0, "y": 1.0}],
        "edges": [{"id": 101, "terminals": [1, 2], "x": None, "y": None}],
    }

    # --- Execution ---
    text = graph_text(graph)

    # --- Assert ---
    assert text.splitlines()[3:] == [
        "  - {id: 1, x: 0, y: 1.5}",
        "  - {id: 2, x: 2, y: 1}",
        "edges:",
        "  - {id: 101, terminals: [1, 2]}",
    ]


@pytest.mark.parametrize(
    "purpose",
    [
        (
            "Nodes lie in one component exactly when no single edge removal separates them, so the triangle is one of "
            "the two-edge-connected components."
        ),
        "A word longer than a line stays whole: " + "two-edge-connected-" * 7 + "components.",
    ],
    ids=["hyphen-at-the-wrap-point", "word-longer-than-a-line"],
)
def test_case_text_reads_back_the_purpose_it_was_given(purpose: str) -> None:
    """The purpose is wrapped only at spaces, so the file reads back the very purpose that was confirmed."""
    # --- Input ---
    case = {"function": "two_edge_connected_components", "graph": "triangle", "purpose": purpose}

    # --- Execution ---
    text = case_text(case)

    # --- Assert ---
    assert yaml.safe_load(text)["purpose"] == purpose
