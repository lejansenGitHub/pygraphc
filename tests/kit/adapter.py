"""The kit's adapter: lists the functions with their inputs and runs one on a graph, as JSON.

`adapter.py list` prints the functions; `adapter.py run` reads a request from stdin and prints its answer. A request
is a case with its graph inline: `{function, graph, arguments}`. The generic runner
`tests/unit_tests/test_cases.py` calls the same functions in its own process.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml
from functions import FUNCTION_BY_NAME, KIND_BY_PARAMETER, MASK_INPUTS, Function, Inputs, Result

TESTS = Path(__file__).parents[1]
GRAPHS = TESTS / "graphs"
CASES = TESTS / "cases"
MOST_NODES = 30
MOST_EDGES = 60
ID_KINDS = {"node", "nodes", "edges"}
KEYED_BY_ID_KINDS = {"value_per_edge", "value_per_node", "values"}
ID_LIST_KINDS = {"nodes", "edges", "set", "sequence"}


def listing() -> dict[str, Any]:
    """Every function with its inputs, result parts and check."""
    return {
        "functions": [
            {
                "name": function.name,
                "inputs": input_listing(function),
                "result": function.result,
                "check": function.check.__doc__ if function.check else None,
            }
            for function in FUNCTION_BY_NAME.values()
        ],
    }


def input_listing(function: Function) -> list[dict[str, Any]]:
    """The parameters of the function's signature, then the masks of the view."""
    parameters = [
        {"name": name, "kind": KIND_BY_PARAMETER[name], "optional": parameter.default is not inspect.Parameter.empty}
        for name, parameter in inspect.signature(function.signature_of).parameters.items()
    ]
    masks = [{"name": name, "kind": kind, "optional": True} for name, kind in MASK_INPUTS.items()]
    return parameters + masks


def input_kinds(function: Function) -> dict[str, str]:
    return {entry["name"]: entry["kind"] for entry in input_listing(function)}


def read_case(name: str) -> dict[str, Any]:
    """The case file as a request, its graph read from the collection."""
    case = yaml.safe_load((CASES / f"{name}.yaml").read_text())
    return {**case, "graph": yaml.safe_load((GRAPHS / f"{case['graph']}.yaml").read_text())}


def inputs_of(request: Mapping[str, Any]) -> tuple[Function, Inputs]:
    """The function of a request and its inputs; refuses unknown functions, arguments and repeated ids."""
    function = FUNCTION_BY_NAME.get(request["function"])
    if function is None:
        raise ValueError(f"{request['function']} is not a function of the kit")
    graph = request["graph"]
    node_ids = [node["id"] for node in graph["nodes"]]
    edge_ids = [edge["id"] for edge in graph["edges"]]
    if len(set(node_ids + edge_ids)) != len(node_ids) + len(edge_ids):
        raise ValueError("an id names more than one node or edge")
    kinds = input_kinds(function)
    arguments = dict(request.get("arguments") or {})
    unknown = set(arguments) - {name for name, kind in kinds.items() if kind != "graph"}
    if unknown:
        raise ValueError(f"{function.name} takes no argument {sorted(unknown)}")
    missing = [
        entry["name"]
        for entry in input_listing(function)
        if entry["kind"] != "graph" and not entry["optional"] and entry["name"] not in arguments
    ]
    if missing:
        raise ValueError(f"{function.name} needs {missing}")
    return function, Inputs(
        directed=bool(graph.get("directed", False)),
        node_ids=node_ids,
        edge_ids=edge_ids,
        edges=[_pygraphc_edge(edge["terminals"]) for edge in graph["edges"]],
        arguments={name: _with_integer_keys(kinds[name], value) for name, value in arguments.items()},
    )


def _pygraphc_edge(terminals: list[Any]) -> tuple[Any, ...]:
    """The terminals as pygraphc's tuple: `[1, 2]` a pair, `[[4, 5], [6]]` in-nodes and out-nodes."""
    return tuple(tuple(part) if isinstance(part, list) else part for part in terminals)


def _with_integer_keys(kind: str, value: Any) -> Any:
    """A map by id with integer keys, as JSON brings them as strings."""
    return {int(key): item for key, item in value.items()} if kind in KEYED_BY_ID_KINDS else value


def normalised(function: Function, result: Result) -> Result:
    """The result parts in one order: groups and sets sorted, maps by integer id; an error stays as it is."""
    return {
        part: value if part == "error" else _normalised_part(function.result[part], value)
        for part, value in result.items()
    }


def _normalised_part(kind: str, value: Any) -> Any:
    if kind == "groups":
        return sorted(sorted(group) for group in value)
    if kind == "set":
        return sorted(value)
    if kind == "sequence":
        return list(value)
    return _with_integer_keys(kind, value)


def agrees(function: Function, expected: Result, actual: Result, inputs: Inputs) -> bool:
    """Whether the actual result is right: by the function's check where it has one, else by equality."""
    expected, actual = normalised(function, expected), normalised(function, actual)
    if function.check is None or "error" in expected:
        return expected == actual
    return function.check(expected, actual, inputs)


def renamed(request: Mapping[str, Any], new_id: Callable[[int], int]) -> dict[str, Any]:
    """The request with every id of its graph, arguments and expected result replaced by `new_id(id)`."""
    function = FUNCTION_BY_NAME[request["function"]]
    kinds = input_kinds(function)
    arguments = {
        name: _renamed_value(kinds[name], value, new_id) for name, value in (request.get("arguments") or {}).items()
    }
    renamed_request = {**request, "graph": renamed_graph(request["graph"], new_id), "arguments": arguments}
    if "expected" in request:
        renamed_request["expected"] = {
            part: value if part == "error" else _renamed_value(function.result[part], value, new_id)
            for part, value in request["expected"].items()
        }
    return renamed_request


def renamed_graph(graph: Mapping[str, Any], new_id: Callable[[int], int]) -> dict[str, Any]:
    """The graph with every node and edge id replaced by `new_id(id)`."""
    return {
        **graph,
        "nodes": [{**node, "id": new_id(node["id"])} for node in graph["nodes"]],
        "edges": [
            {**edge, "id": new_id(edge["id"]), "terminals": _renamed_terminals(edge["terminals"], new_id)}
            for edge in graph["edges"]
        ],
    }


def _renamed_terminals(terminals: list[Any], new_id: Callable[[int], int]) -> list[Any]:
    return [[new_id(end) for end in part] if isinstance(part, list) else new_id(part) for part in terminals]


def _renamed_value(kind: str, value: Any, new_id: Callable[[int], int]) -> Any:
    if kind == "node":
        return new_id(value)
    if kind in ID_LIST_KINDS:
        return [new_id(item) for item in value]
    if kind == "groups":
        return [[new_id(member) for member in group] for group in value]
    if kind in KEYED_BY_ID_KINDS:
        return {new_id(int(key)): item for key, item in value.items()}
    return value


def run(request: Mapping[str, Any]) -> dict[str, Any]:
    """The result of the function's first form, or the error it raises."""
    try:
        function, inputs = inputs_of(request)
        return {"result": normalised(function, function.forms[0].call(inputs))}
    except Exception as error:
        return {"error": {"type": type(error).__name__, "message": str(error)}}


def _within_limits(request: Mapping[str, Any]) -> None:
    graph = request["graph"]
    if len(graph["nodes"]) > MOST_NODES or len(graph["edges"]) > MOST_EDGES:
        raise ValueError(f"a graph of the kit has at most {MOST_NODES} nodes and {MOST_EDGES} edges")


def main(command: str) -> None:
    """`list` or `run`, the answer as one JSON line on stdout."""
    if command == "list":
        answer = listing()
    elif command == "run":
        request = json.load(sys.stdin)
        try:
            _within_limits(request)
        except ValueError as error:
            answer = {"error": {"type": "ValueError", "message": str(error)}}
        else:
            answer = run(request)
    else:
        raise SystemExit("usage: adapter.py list | run < request.json")
    sys.stdout.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
