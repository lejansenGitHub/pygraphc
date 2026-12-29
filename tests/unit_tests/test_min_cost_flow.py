"""Tests for the minimum-cost flow.

``_assert_optimal`` certifies a result without trusting the algorithm: a feasible
flow is of least cost exactly when its residual network has no negative cycle.
"""

import random
import subprocess
import sys
from array import array
from collections.abc import Sequence

import pytest

import pygraphc
from pygraphc import Graph, MinCostFlow

Edges = list[tuple[int, int]]


def _has_negative_cycle(node_count: int, arcs: list[tuple[int, int, int]]) -> bool:
    """Bellman-Ford from a virtual source at distance 0 to every node."""
    distances = [0] * node_count
    for _ in range(node_count):
        changed = False
        for tail, head, cost in arcs:
            if distances[tail] + cost < distances[head]:
                distances[head] = distances[tail] + cost
                changed = True
        if not changed:
            return False
    return True


def _assert_optimal(
    node_count: int,
    edges: Edges,
    capacities: Sequence[int],
    costs: Sequence[int],
    supplies: Sequence[int],
    result: MinCostFlow | None,
) -> None:
    """Conservation, capacity bounds, the reported cost and no negative residual cycle; nodes are 0 .. n - 1."""
    assert result is not None
    flows = result.edge_flows.tolist()
    assert len(flows) == len(edges)
    balances = [0] * node_count
    residual_arcs = []
    for (tail, head), capacity, cost, flow in zip(edges, capacities, costs, flows, strict=True):
        assert 0 <= flow <= capacity
        balances[tail] += flow
        balances[head] -= flow
        if flow < capacity:
            residual_arcs.append((tail, head, cost))
        if flow > 0:
            residual_arcs.append((head, tail, -cost))
    assert balances == list(supplies)
    assert result.total_cost == sum(flow * cost for flow, cost in zip(flows, costs, strict=True))
    assert not _has_negative_cycle(node_count, residual_arcs)


def _solve(
    node_count: int, edges: Edges, capacities: Sequence[int], costs: Sequence[int], supplies: Sequence[int]
) -> MinCostFlow | None:
    return Graph(range(node_count), edges, directed=True).min_cost_flow(capacities, costs, supplies)


# ── Small cases checked by hand ──


@pytest.mark.parametrize(
    ("node_count", "edges", "capacities", "costs", "supplies", "expected_flows", "expected_cost"),
    [
        pytest.param(2, [(0, 1)], [5], [3], [4, -4], [4], 12, id="single_edge"),
        pytest.param(3, [(0, 1), (1, 2), (0, 2)], [9, 9, 9], [1, 1, 3], [2, 0, -2], [2, 2, 0], 4, id="cheaper_detour"),
        pytest.param(3, [(0, 1), (1, 2), (0, 2)], [1, 9, 9], [1, 1, 3], [2, 0, -2], [1, 1, 1], 5, id="full_detour"),
        pytest.param(2, [(0, 1)] * 3, [1, 1, 1], [5, 2, 3], [2, -2], [0, 1, 1], 5, id="parallel_edges"),
        pytest.param(2, [(0, 1), (1, 0)], [9, 9], [1, 1], [0, 0], [0, 0], 0, id="no_supply"),
        pytest.param(2, [(0, 1), (0, 1)], [0, 4], [1, 9], [3, -3], [0, 3], 27, id="zero_capacity"),
        pytest.param(4, [(0, 3)], [1], [7], [1, 0, 0, -1], [1], 7, id="isolated_nodes"),
        pytest.param(2, [(0, 1)], [2], [0], [2, -2], [2], 0, id="zero_costs"),
        pytest.param(
            4,
            [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)],
            [4, 2, 2, 3, 5],
            [1, 5, 1, 6, 1],
            [5, 0, 0, -5],
            [3, 2, 2, 1, 4],
            25,
            id="two_routes_with_a_bottleneck",
        ),
    ],
)
def test_small_flow(
    node_count: int,
    edges: Edges,
    capacities: list[int],
    costs: list[int],
    supplies: list[int],
    expected_flows: list[int],
    expected_cost: int,
) -> None:
    """Each optimum is unique, so the flow per edge is fixed as well."""
    result = _solve(node_count, edges, capacities, costs, supplies)

    # --- Assert ---
    _assert_optimal(node_count, edges, capacities, costs, supplies, result)
    assert result is not None
    assert result.edge_flows.tolist() == expected_flows
    assert result.total_cost == expected_cost


def test_negative_cost_edge_is_preferred() -> None:
    """A negative cost lowers the total like any other cost."""
    result = _solve(3, [(0, 1), (1, 2), (0, 2)], [5, 5, 5], [4, -3, 2], [3, 0, -3])

    assert result is not None
    assert result.edge_flows.tolist() == [3, 3, 0]
    assert result.total_cost == 3


def test_negative_cycle_is_filled_without_any_supply() -> None:
    """Capacities are finite, so a negative cycle is not an error: it carries flow up to its bottleneck."""
    result = _solve(3, [(0, 1), (1, 2), (2, 0)], [4, 2, 3], [-1, -1, 1], [0, 0, 0])

    assert result is not None
    assert result.edge_flows.tolist() == [2, 2, 2]
    assert result.total_cost == -2


def test_self_loop_carries_flow_only_at_negative_cost() -> None:
    """A self-loop moves nothing between nodes, so only its own cost decides."""
    edges = [(0, 0), (0, 0), (0, 0), (0, 1)]

    result = _solve(2, edges, [7, 7, 7, 1], [-2, 0, 3, 1], [1, -1])

    assert result is not None
    assert result.edge_flows.tolist() == [7, 0, 0, 1]
    assert result.total_cost == -13


def test_node_ids_need_not_be_indices() -> None:
    """Supplies follow the order of ``node_ids``, whatever the ids are."""
    result = pygraphc.min_cost_flow([30, 10, 20], [(10, 20), (20, 30)], [4, 4], [1, 1], [-4, 4, 0])

    assert result is not None
    assert result.edge_flows.tolist() == [4, 4]
    assert result.total_cost == 8


@pytest.mark.parametrize("node_count", [0, 1, 2, 5])
def test_graph_without_edges(node_count: int) -> None:
    """Without edges and supplies the empty flow is optimal."""
    result = _solve(node_count, [], [], [], [0] * node_count)

    assert result is not None
    assert result.edge_flows.tolist() == []
    assert result.total_cost == 0


def test_split_endpoint_lists_give_the_same_flow() -> None:
    """``Graph(node_ids, src, dst)`` stores its edges in another layout."""
    graph = Graph([0, 1, 2], [0, 1, 0], [1, 2, 2], directed=True)

    result = graph.min_cost_flow([9, 9, 9], [1, 1, 3], [2, 0, -2])

    assert result is not None
    assert result.edge_flows.tolist() == [2, 2, 0]


# ── Infeasible instances ──


@pytest.mark.parametrize(
    ("node_count", "edges", "capacities", "supplies"),
    [
        pytest.param(2, [(0, 1)], [1], [2, -2], id="capacity_too_small"),
        pytest.param(2, [(1, 0)], [9], [1, -1], id="edge_points_the_other_way"),
        pytest.param(2, [], [], [1, -1], id="no_edges"),
        pytest.param(4, [(0, 1), (2, 3)], [9, 9], [1, 0, 0, -1], id="sink_in_another_component"),
        pytest.param(4, [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3)], [9, 9, 9, 9, 1], [2, 0, 0, -2], id="late_bottleneck"),
        pytest.param(2, [(0, 0), (1, 1)], [9, 9], [1, -1], id="only_self_loops"),
    ],
)
def test_infeasible_instance_returns_none(
    node_count: int, edges: Edges, capacities: list[int], supplies: list[int]
) -> None:
    """No feasible flow is an answer, not an input error."""
    assert _solve(node_count, edges, capacities, [1] * len(edges), supplies) is None


def test_large_infeasible_instance_is_recognized() -> None:
    """An excess that can wander through many nodes still ends when it cannot reach a sink."""
    node_count = 2_000
    edges = [(node_id, node_id + 1) for node_id in range(node_count - 1)]
    edges += [(head, tail) for tail, head in edges]
    capacities = [10] * len(edges)
    capacities[node_count - 2] = 4

    assert _solve(node_count, edges, capacities, [1] * len(edges), [5, *[0] * (node_count - 2), -5]) is None


# ── Input errors ──


@pytest.mark.parametrize(
    ("capacities", "costs", "supplies", "message"),
    [
        pytest.param([1], [1, 1], [0, 0, 0], "capacities length 1 does not match edge count 2", id="capacities"),
        pytest.param([1, 1], [1, 1, 1], [0, 0, 0], "costs length 3 does not match edge count 2", id="costs"),
        pytest.param([1, 1], [1, 1], [0, 0], "supplies length 2 does not match node count 3", id="supplies"),
        pytest.param([1, 1], [1, 1], [2, 0, -1], "supplies must sum to 0, got 1", id="unbalanced"),
        pytest.param([1, -1], [1, 1], [0, 0, 0], "capacity of edge 1 is negative", id="negative_capacity"),
    ],
)
@pytest.mark.parametrize("container", [list, lambda values: array("q", values)], ids=["list", "buffer"])
def test_malformed_input_raises_value_error(
    container: type[list[int]], capacities: list[int], costs: list[int], supplies: list[int], message: str
) -> None:
    """The message names the argument or the edge, so that a mistake is not taken for an infeasible problem."""
    graph = Graph([0, 1, 2], [(0, 1), (1, 2)], directed=True)

    with pytest.raises(ValueError, match=message):
        graph.min_cost_flow(container(capacities), container(costs), container(supplies))


@pytest.mark.parametrize(
    ("capacities", "costs", "supplies"),
    [
        pytest.param([1.0], [1], [1, -1], id="capacities"),
        pytest.param([1], [1.0], [1, -1], id="costs"),
        pytest.param([1], [1], [1.0, -1.0], id="supplies"),
        pytest.param([1.5], [1], [1, -1], id="fraction"),
    ],
)
def test_non_integers_raise_type_error(capacities: list[int], costs: list[int], supplies: list[int]) -> None:
    """Rounding would silently change the problem, whether the floats come as a list or as a float64 buffer."""
    arguments = [capacities, costs, supplies]
    buffers = [array("d" if isinstance(values[0], float) else "q", values) for values in arguments]

    # --- Assert ---
    with pytest.raises(TypeError):
        _solve(2, [(0, 1)], *arguments)
    with pytest.raises(TypeError):
        _solve(2, [(0, 1)], *buffers)


def test_undirected_graph_is_refused() -> None:
    """Without a direction there is no telling which way an edge carries its flow, as graph and as view."""
    graph = Graph([0, 1], [(0, 1)])

    with pytest.raises(TypeError, match="requires a directed graph"):
        graph.min_cost_flow([1], [1], [0, 0])
    with pytest.raises(TypeError, match="requires a directed graph"):
        graph.without_edges([]).min_cost_flow([1], [1], [0, 0])


def test_multi_terminal_edge_is_refused() -> None:
    """What a flow through an edge of several in- or out-terminals means is not defined yet."""
    graph = Graph([0, 1, 2], [((0,), (1, 2))], directed=True)

    with pytest.raises(NotImplementedError):
        graph.min_cost_flow([1], [1], [0, 0, 0])


# ── 64-bit range ──


@pytest.mark.parametrize(
    ("capacities", "costs", "supplies"),
    [
        pytest.param([2**62, 2**62], [0, 0], [0, 0], id="capacities"),
        pytest.param([1, 1], [0, 0], [2**62, -(2**62)], id="supplies"),
        pytest.param([1, 1], [0, 0], [-(2**63), 0], id="smallest_supply"),
        pytest.param([1, 1], [2**58 // 3 + 1, 0], [0, 0], id="cost"),
        pytest.param([1, 1], [0, -(2**63)], [0, 0], id="smallest_cost"),
        pytest.param([2**64, 1], [0, 0], [0, 0], id="not_an_int64"),
        pytest.param([2**40, 1], [-(2**40), 0], [0, 0], id="total_cost"),
    ],
)
def test_too_large_numbers_raise_overflow_error(capacities: list[int], costs: list[int], supplies: list[int]) -> None:
    """Nothing wraps around: the bounds are checked before the first push, the total when it is known."""
    with pytest.raises(OverflowError):
        _solve(2, [(0, 0), (0, 1)], capacities, costs, supplies)


def test_node_price_out_of_range_raises_overflow_error() -> None:
    """Every scaled cost fits, but the prices along the path add up beyond the range."""
    node_count = 1_000
    edges = [(node_id, node_id + 1) for node_id in range(node_count - 1)]

    with pytest.raises(OverflowError, match="node prices"):
        _solve(node_count, edges, [1] * len(edges), [2**50] * len(edges), [1, *[0] * (node_count - 2), -1])


def test_numbers_just_inside_the_range_are_solved_exactly() -> None:
    """The largest cost three scaled units allow, and capacities and supplies that sum to 2**63 - 1."""
    capacity, cost = 2**61 - 2, 2**58 // 3
    volume = 2 * capacity + 2 + 3 + capacity
    slack = 2**63 - 1 - volume

    result = _solve(2, [(0, 1), (0, 1), (1, 0)], [capacity, 3, slack], [0, cost, 0], [capacity + 1, -capacity - 1])

    assert result is not None
    assert result.edge_flows.tolist() == [capacity, 1, 0]
    assert result.total_cost == cost


def _instance_near_the_cost_bound(seed: int) -> tuple[int, Edges, list[int], list[int], list[int]]:
    """A feasible instance on a path in both directions with chords, costs up to the largest one allowed."""
    rng = random.Random(seed)
    node_count = rng.randint(20, 60)
    edges = [(node_id, node_id + 1) for node_id in range(node_count - 1)]
    edges += [(head, tail) for tail, head in edges]
    edges += [(rng.randrange(node_count), rng.randrange(node_count)) for _ in range(node_count // 2)]
    capacities = [rng.randint(0, 20) for _ in edges]
    largest_cost = 2**58 // (node_count + 1) // rng.choice([1, 2, 4])
    costs = [rng.choice([-largest_cost, 0, largest_cost, rng.randint(0, largest_cost)]) for _ in edges]
    supplies = [0] * node_count
    for (tail, head), capacity in zip(edges, capacities, strict=True):
        flow = rng.randint(0, capacity)
        supplies[tail] += flow
        supplies[head] -= flow
    return node_count, edges, capacities, costs, supplies


@pytest.mark.parametrize("seed", [182, 252, 444, 1_021, 10_281_122])
def test_costs_near_the_bound_are_solved(seed: int) -> None:
    """The search for an optimal flow must not itself run out of the range that the answer fits into.

    The first four were refused when the finest epsilon was tried first with prices from 0 down. The last one runs out
    of range in that attempt even with the whole range below it, and is solved without the attempt.
    """
    instance = _instance_near_the_cost_bound(seed)

    _assert_optimal(*instance, _solve(*instance))


# ── Input buffers ──


def test_buffers_and_sequences_give_the_same_result() -> None:
    """int64 buffers are read in place, everything else item by item; the caller's arrays stay as they are."""
    edges = [(0, 1), (1, 2), (0, 2)]
    from_lists = _solve(3, edges, [1, 9, 9], [1, 1, 3], [2, 0, -2])
    buffers = [array("q", [1, 9, 9]), array("q", [1, 1, 3]), array("q", [2, 0, -2])]
    from_buffers = _solve(3, edges, *buffers)
    from_narrow_buffers = _solve(3, edges, *(array("i", buffer) for buffer in buffers))

    # --- Assert ---
    assert from_lists is not None
    assert from_buffers == from_lists
    assert from_narrow_buffers == from_lists
    assert [buffer.tolist() for buffer in buffers] == [[1, 9, 9], [1, 1, 3], [2, 0, -2]]


def test_numpy_arrays_give_the_same_result() -> None:
    """Native int64 in place; other widths, strides and byte orders through the conversion."""
    numpy = pytest.importorskip("numpy")
    edges = [(0, 1), (1, 2), (0, 2)]
    expected = _solve(3, edges, [1, 9, 9], [1, 1, 3], [2, 0, -2])

    for dtype in ("int64", "int32", ">i8"):
        columns = (numpy.array(values, dtype=dtype) for values in ([1, 9, 9], [1, 1, 3], [2, 0, -2]))
        assert _solve(3, edges, *columns) == expected
    strided = numpy.array([[1, 1], [9, 1], [9, 3]], dtype="int64")
    assert _solve(3, edges, strided[:, 0], strided[:, 1], [2, 0, -2]) == expected


# ── Masked views ──


def test_masked_edge_carries_no_flow() -> None:
    """The flow takes the next best route, and the masked entries are not even checked."""
    graph = Graph([0, 1, 2], [(0, 1), (1, 2), (0, 2)], directed=True)

    result = graph.without_edges([1]).min_cost_flow([9, -1, 9], [1, 2**63 - 1, 3], [2, 0, -2])

    assert result is not None
    assert result.edge_flows.tolist() == [0, 0, 2]
    assert result.total_cost == 6


def test_masked_edge_can_make_the_instance_infeasible() -> None:
    """The only way from source to sink is excluded, although its capacity would do."""
    graph = Graph([0, 1], [(0, 1)], directed=True)

    assert graph.without_edges([0]).min_cost_flow([1], [1], [1, -1]) is None


def test_masked_node_takes_its_edges_and_its_supply_out() -> None:
    """The supply of a masked node is ignored like the capacity of a masked edge."""
    graph = Graph([0, 1, 2, 3], [(0, 1), (1, 2), (0, 2), (1, 1), (3, 2)], directed=True)
    view = graph.without_nodes([1])

    result = view.min_cost_flow([9, 9, 9, 9, 9], [1, 1, 3, -1, 1], [2, 50, -2, 0])

    # --- Assert ---
    assert result is not None
    assert result.edge_flows.tolist() == [0, 0, 2, 0, 0]
    assert result.total_cost == 6
    with pytest.raises(ValueError, match="supplies must sum to 0, got -2"):
        view.min_cost_flow([9, 9, 9, 9, 9], [1, 1, 3, -1, 1], [0, 2, -2, 0])


def test_edge_with_a_masked_terminal_carries_no_flow() -> None:
    """A two-terminal edge with one active terminal joins nothing."""
    graph = Graph([0, 1], [(0, 1), (0, 1)], directed=True)

    result = graph.without_terminals([(0, 1)]).min_cost_flow([5, 5], [1, 4], [2, -2])

    assert result is not None
    assert result.edge_flows.tolist() == [0, 2]


# ── Optimality of random instances ──


def _random_instance(seed: int) -> tuple[int, Edges, list[int], list[int], list[int]]:
    """A feasible instance: the supplies are the balances of a random flow within the capacities."""
    rng = random.Random(seed)
    node_count = rng.randint(1, 30)
    edges = [(rng.randrange(node_count), rng.randrange(node_count)) for _ in range(rng.randint(0, 120))]
    capacities = [rng.choice([0, 1, 1, 3, 100]) for _ in edges]
    lowest_cost, highest_cost = rng.choice([(0, 0), (0, 1), (1, 1), (0, 1_000), (-5, 5), (-1_000_000, 1_000_000)])
    costs = [rng.randint(lowest_cost, highest_cost) for _ in edges]
    supplies = [0] * node_count
    for (tail, head), capacity in zip(edges, capacities, strict=True):
        flow = rng.randint(0, capacity)
        supplies[tail] += flow
        supplies[head] -= flow
    return node_count, edges, capacities, costs, supplies


@pytest.mark.parametrize("seed", range(300))
def test_random_flow_is_certified_optimal(seed: int) -> None:
    """The certificate needs no second implementation and covers ties, negative cycles and parallel edges."""
    instance = _random_instance(seed)

    _assert_optimal(*instance, _solve(*instance))


@pytest.mark.parametrize("node_count", [2, 3, 50, 1_500])
def test_source_at_the_end_of_a_path_feeds_every_other_node(node_count: int) -> None:
    """Every unit has one way to go, up to the full length; the answer is the sum of the distances."""
    edges = [(node_id, node_id + 1) for node_id in range(node_count - 1)]
    edges += [(head, tail) for tail, head in edges]
    supplies = [node_count - 1, *[-1] * (node_count - 1)]

    result = _solve(node_count, edges, [node_count] * len(edges), [1] * len(edges), supplies)

    # --- Assert ---
    assert result is not None
    assert result.edge_flows.tolist() == [*range(node_count - 1, 0, -1), *[0] * (node_count - 1)]
    assert result.total_cost == node_count * (node_count - 1) // 2


def _solve_flow_across_a_lattice(row_length: int, row_count: int) -> None:
    """The upper half of a lattice with random costs feeds the lower half; certify the result."""
    rng = random.Random(0)
    node_ids = range(row_length * row_count)
    neighbors = [(node_id, node_id + 1) for node_id in node_ids if (node_id + 1) % row_length]
    neighbors += [(node_id, node_id + row_length) for node_id in node_ids[:-row_length]]
    edges = neighbors + [(head, tail) for tail, head in neighbors]
    capacities = [len(node_ids)] * len(edges)
    costs = [rng.randint(1, 10) for _ in edges]
    supplies = [1] * (len(node_ids) // 2) + [-1] * (len(node_ids) // 2)

    result = _solve(len(node_ids), edges, capacities, costs, supplies)

    _assert_optimal(len(node_ids), edges, capacities, costs, supplies, result)


def test_flow_along_a_narrow_lattice_is_certified_optimal() -> None:
    """All flow travels far, which takes several phases with many price updates each."""
    _solve_flow_across_a_lattice(row_length=4, row_count=120)


def test_flow_across_a_square_lattice_is_certified_optimal() -> None:
    """Many routes of nearly equal cost, so later phases have cycles to cancel."""
    _solve_flow_across_a_lattice(row_length=30, row_count=30)


def test_large_circulation_with_negative_costs_is_certified_optimal() -> None:
    """No supply at all: the least cost comes from thousands of interlocking negative cycles."""
    rng = random.Random(0)
    node_count = 1_000
    edges = [(rng.randrange(node_count), rng.randrange(node_count)) for _ in range(3 * node_count)]
    capacities = [rng.randint(1, 5) for _ in edges]
    costs = [rng.choice([-1, -1, -1, 1_000, -1_000]) for _ in edges]
    supplies = [0] * node_count

    result = _solve(node_count, edges, capacities, costs, supplies)

    _assert_optimal(node_count, edges, capacities, costs, supplies, result)


def test_the_flow_is_the_same_in_another_process() -> None:
    """All routes cost the same here, so only the algorithm picks the flow, and it uses neither hashes nor addresses."""
    width = 12
    node_count = width * width
    neighbors = [(node_id, node_id + 1) for node_id in range(node_count) if (node_id + 1) % width]
    neighbors += [(node_id, node_id + width) for node_id in range(node_count - width)]
    edges = neighbors + [(head, tail) for tail, head in neighbors]
    capacities, costs = [2] * len(edges), [1] * len(edges)
    supplies = [1] * width + [0] * (node_count - 2 * width) + [-1] * width
    program = (
        "from pygraphc import min_cost_flow\n"
        f"result = min_cost_flow(range({node_count}), {edges}, {capacities}, {costs}, {supplies})\n"
        "print(result.edge_flows.tolist())"
    )
    result = _solve(node_count, edges, capacities, costs, supplies)

    outputs = {
        subprocess.run(
            [sys.executable, "-c", program], env={"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True
        ).stdout.strip()
        for seed in ("1", "2")
    }

    # --- Assert ---
    assert result is not None
    assert outputs == {str(result.edge_flows.tolist())}


def test_result_does_not_depend_on_earlier_calls() -> None:
    """Every call starts from the parsed graph alone, so one graph answers many cost vectors."""
    node_count, edges, capacities, costs, supplies = _random_instance(7)
    graph = Graph(range(node_count), edges, directed=True)
    first = graph.min_cost_flow(capacities, costs, supplies)
    graph.min_cost_flow(capacities, [-cost for cost in costs], supplies)

    assert graph.min_cost_flow(capacities, costs, supplies) == first
