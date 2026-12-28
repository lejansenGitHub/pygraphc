"""Deterministic flow problems for the performance tiers.

Every generator returns a feasible ``FlowInstance`` and is seeded, so equal arguments
give equal problems. The total supply grows with the number of nodes on all of them but
``path``, so an algorithm that sends one path of flow at a time is quadratic here.

The instruction tier also imports this module with the merge base installed, so it may only import names from
pygraphc that an older build has; a missing method is reported when a scenario is prepared.
"""

from __future__ import annotations

import random
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from performance_tests import shapes
from pygraphc import Graph

if TYPE_CHECKING:
    from pygraphc import MinCostFlow


@dataclass
class FlowInstance:
    """A flow problem under construction: nodes are 0 .. n - 1, one entry of ``supplies`` each."""

    supplies: list[int]
    edges: list[tuple[int, int]] = field(default_factory=list)
    capacities: list[int] = field(default_factory=list)
    costs: list[int] = field(default_factory=list)

    def add_edge(self, tail: int, head: int, capacity: int, cost: int) -> None:
        self.edges.append((tail, head))
        self.capacities.append(capacity)
        self.costs.append(cost)

    def solver(self) -> Callable[[], MinCostFlow | None]:
        """The call to measure: the graph is parsed and the numbers are int64 buffers."""
        solve = Graph(range(len(self.supplies)), self.edges, directed=True).min_cost_flow
        arguments = [array("q", values) for values in (self.capacities, self.costs, self.supplies)]
        return lambda: solve(*arguments)


def path(node_count: int) -> FlowInstance:
    """One unit from the first node to the last: the longest augmenting path a graph can have."""
    instance = FlowInstance([1, *[0] * (node_count - 2), -1])
    for tail, head in shapes.path(node_count)[1]:
        instance.add_edge(tail, head, 2, 1)
    return instance


def feeding_path(node_count: int) -> FlowInstance:
    """A path in both directions whose first node feeds all others: the flow crosses n / 2 edges on average."""
    instance = FlowInstance([node_count - 1, *[-1] * (node_count - 1)])
    for tail, head in shapes.path(node_count)[1]:
        instance.add_edge(tail, head, node_count, 1)
        instance.add_edge(head, tail, node_count, 1)
    return instance


def alternating_path(node_count: int) -> FlowInstance:
    """A path in both directions on which every second node feeds the others."""
    pair_count = node_count // 2
    instance = FlowInstance([1, -1] * pair_count)
    for tail, head in shapes.path(2 * pair_count)[1]:
        instance.add_edge(tail, head, node_count, 1)
        instance.add_edge(head, tail, node_count, 1)
    return instance


def lattice(node_count: int) -> FlowInstance:
    """A lattice in both directions; one node in eight sends a unit and one in eight takes one."""
    rng = random.Random(0)
    node_ids, edges = shapes.lattice(node_count)
    instance = FlowInstance([0] * len(node_ids))
    for first, second in edges:
        for tail, head in ((first, second), (second, first)):
            instance.add_edge(tail, head, rng.randint(1, 5), rng.randint(1, 10))
    chosen = rng.sample(node_ids, 2 * (len(node_ids) // 8))
    for source, sink in zip(chosen[::2], chosen[1::2], strict=True):
        instance.supplies[source] = 1
        instance.supplies[sink] = -1
    return instance


def narrow_lattice(node_count: int, seed: int = 0) -> FlowInstance:
    """Four long rows in both directions with random costs, whose left half feeds the right half.

    A unit travels n / 8 columns on average, and all of them pass the four edges in the middle.
    """
    rng = random.Random(seed)
    row_count = 4
    column_count = node_count // row_count
    half = row_count * (column_count // 2)
    middle = row_count * (column_count % 2)
    instance = FlowInstance([1] * half + [0] * middle + [-1] * half)
    for node_id in range(row_count * column_count):
        neighbors = [node_id + 1] if (node_id + 1) % row_count else []
        if node_id + row_count < row_count * column_count:
            neighbors.append(node_id + row_count)
        for neighbor in neighbors:
            instance.add_edge(node_id, neighbor, node_count, rng.randint(1, 10))
            instance.add_edge(neighbor, node_id, node_count, rng.randint(1, 10))
    return instance


def assignment(node_count: int) -> FlowInstance:
    """Bipartite assignment: every left node picks one of five right nodes, each used once."""
    rng = random.Random(0)
    side = node_count // 2
    instance = FlowInstance([1] * side + [-1] * side)
    for left in range(side):
        rights = [left, *(rng.randrange(side) for _ in range(4))]
        for right in rights:
            instance.add_edge(left, side + right, 1, rng.randint(1, 1_000))
    return instance


def hub(node_count: int) -> FlowInstance:
    """Every source reaches every sink through node 0, and one sink directly at a random price."""
    rng = random.Random(0)
    side = (node_count - 1) // 2
    instance = FlowInstance([0] + [1] * side + [-1] * side)
    for source in range(1, side + 1):
        instance.add_edge(source, 0, 2, rng.randint(1, 1_000))
        instance.add_edge(0, side + source, 2, rng.randint(1, 1_000))
        instance.add_edge(source, side + rng.randint(1, side), 1, rng.randint(1, 2_000))
    return instance


def corners_and_cells(node_count: int, base_cost: int, extra_cost: int) -> FlowInstance:
    """A brick wall whose corners feed the cells between them, while cells trade units at a high price.

    Every corner has four units to give, one to four to each cell around it, at no cost;
    the lower bound of one is already taken out of the supplies. A cell takes twice its
    corners less four, the one around the wall as well, and the cell in the middle eight
    more. Two cells that share an edge exchange any number of units at ``base_cost``, plus
    ``extra_cost`` at every second edge. The supply grows with the wall, yet the least cost
    does not: almost all units stay local, and the few others have many equally good ways.
    """
    width = max(4, round((node_count * 2 / 3) ** 0.5))
    corner_count = width * width
    instance = FlowInstance([0] * (corner_count + 1))
    outer_cell = corner_count
    instance.supplies[outer_cell] = 4
    cells: dict[tuple[int, int], int] = {}

    def has_vertical_edge(row: int, column: int) -> bool:
        return 0 <= row < width - 1 and (column in {0, width - 1} or (row + column) % 2 == 0)

    def cell(row: int, column: int) -> int:
        """The cell of a unit square; two squares without an edge between them are one brick."""
        if not (0 <= row < width - 1 and 0 <= column < width - 1):
            return outer_cell
        square = (row, column if has_vertical_edge(row, column) else column - 1)
        if square not in cells:
            cells[square] = len(instance.supplies)
            instance.supplies.append(4)
        return cells[square]

    unbounded = 4 * corner_count
    for corner in range(corner_count):
        row, column = divmod(corner, width)
        right_below, left_below = cell(row, column), cell(row, column - 1)
        left_above, right_above = cell(row - 1, column - 1), cell(row - 1, column)
        edges_with_next_cell = (
            (column + 1 < width, right_below),
            (has_vertical_edge(row, column), left_below),
            (column > 0, left_above),
            (has_vertical_edge(row - 1, column), right_above),
        )
        instance.supplies[corner] = 4
        for exists, next_cell in edges_with_next_cell:
            if exists:
                instance.add_edge(corner, next_cell, 3, 0)
                instance.supplies[corner] -= 1
                instance.supplies[next_cell] -= 1
        price = base_cost + (row + column) % 2 * extra_cost
        for exists, first, second in (
            (column + 1 < width, right_above, right_below),
            (has_vertical_edge(row, column), left_below, right_below),
        ):
            if exists:
                instance.add_edge(first, second, unbounded, price)
                instance.add_edge(second, first, unbounded, price)
    instance.supplies[cell(width // 2, width // 2)] -= 8
    return instance
