"""Runs the cases of `min_cost_flow`: small graphs with their flow, each drawn and explained in its file.

The `supply` of a node says how many units start or end there: positive = this many units start here, negative = this
many must arrive here, 0 = whatever comes in goes out again. An edge carries up to its `capacity`, and every unit on
it costs its `cost`.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import pytest
import yaml

from pygraphc import min_cost_flow

CASES = {path.stem: path for path in sorted((Path(__file__).parent / "cases").glob("min-cost-flow-*.yaml"))}

NODE_ID_OFFSET = 1000
"""Node id of a node: its index plus this, so a node id is never mistaken for an index."""


@pytest.mark.parametrize("case_id", list(CASES))
def test_case(case_id: str) -> None:
    """The flow of every edge and the total cost are the expected ones, or there is no feasible flow."""
    # --- Input ---
    case = yaml.safe_load(CASES[case_id].read_text())
    nodes, edges = case["graph"]["nodes"], case["graph"]["edges"]
    node_id = {node["id"]: NODE_ID_OFFSET + index for index, node in enumerate(nodes)}

    # --- Execution ---
    result = min_cost_flow(
        list(node_id.values()),
        [(node_id[edge["from"]], node_id[edge["to"]]) for edge in edges],
        capacities=[edge["capacity"] for edge in edges],
        costs=[edge["cost"] for edge in edges],
        supplies=[node["supply"] for node in nodes],
    )

    # --- Assert ---
    assert (result is not None) == case["expected"]["feasible"]
    if result is None:
        return
    assert result.total_cost == case["expected"]["total_cost"]
    assert dict(zip((edge["id"] for edge in edges), result.edge_flows, strict=True)) == case["expected"]["flow"]


@pytest.mark.parametrize("case_id", list(CASES))
def test_expected_flow_is_the_only_cheapest_one(case_id: str) -> None:
    """Trying every possible flow, without the library, gives the expected one and no other at the same cost."""
    # --- Input ---
    case = yaml.safe_load(CASES[case_id].read_text())
    edges = case["graph"]["edges"]

    # --- Execution ---
    flows_by_cost: dict[int, list[dict[str, int]]] = {}
    for units in product(*(range(edge["capacity"] + 1) for edge in edges)):
        flow = {edge["id"]: amount for edge, amount in zip(edges, units, strict=True)}
        if _meets_every_supply(case["graph"], flow):
            total_cost = sum(edge["cost"] * flow[edge["id"]] for edge in edges)
            flows_by_cost.setdefault(total_cost, []).append(flow)

    # --- Assert ---
    assert bool(flows_by_cost) == case["expected"]["feasible"]
    if flows_by_cost:
        least_cost = min(flows_by_cost)
        assert least_cost == case["expected"]["total_cost"]
        assert flows_by_cost[least_cost] == [case["expected"]["flow"]]


def _meets_every_supply(graph: dict[str, list[dict[str, Any]]], flow: dict[str, int]) -> bool:
    """Whether what leaves each node minus what enters it is its supply."""
    surplus = {node["id"]: -node["supply"] for node in graph["nodes"]}
    for edge in graph["edges"]:
        surplus[edge["from"]] += flow[edge["id"]]
        surplus[edge["to"]] -= flow[edge["id"]]
    return not any(surplus.values())
