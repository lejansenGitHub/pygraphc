"""The minimum-cost flow must scale close to linearly on the shapes flow problems come in.

Cost scaling promises no linear bound; what these cases pin is that the number of passes
over the graph grows slowly with its size.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from performance_tests import flow_shapes
from performance_tests.complexity.scaling import (
    START_SIZE,
    assert_scales_linearly,
    assert_scales_superlinearly,
    measure_scaling,
)
from performance_tests.flow_shapes import FlowInstance

pytestmark = pytest.mark.performance

SHAPES: dict[str, Callable[[int], FlowInstance]] = {
    "path": flow_shapes.path,
    "feeding_path": flow_shapes.feeding_path,
    "alternating_path": flow_shapes.alternating_path,
    "lattice": flow_shapes.lattice,
    "assignment": flow_shapes.assignment,
    "hub": flow_shapes.hub,
    "corners_and_cells": lambda size: flow_shapes.corners_and_cells(size, base_cost=1, extra_cost=0),
    "corners_and_cells_two_costs": lambda size: flow_shapes.corners_and_cells(size, base_cost=10_000, extra_cost=1),
}
START_SIZES = {"corners_and_cells": 32_000, "corners_and_cells_two_costs": 32_000}
"""Where to start the two shapes whose work changes on the way.

At 4,000 to 16,000 nodes the first phase of cost scaling nearly solves them alone (two costs: 1.5 ms and 6.4 ms);
beyond, a second phase joins (72 ms at 64,000). Doublings across that change measure the change: from 4,000 nodes on,
seven runs of ``corners_and_cells_two_costs`` fitted exponents from 1.33 to 1.55, on both sides of the limit. From
32,000 on the work is of one kind, and the runs fitted 1.19 to 1.27.
"""


def _prepare(shape: Callable[[int], FlowInstance]) -> Callable[[int], Callable[[], object]]:
    def prepare(size: int) -> Callable[[], object]:
        solve = shape(size).solver()

        def solve_feasible_instance() -> None:
            assert solve() is not None

        return solve_feasible_instance

    return prepare


@pytest.mark.parametrize("shape_name", list(SHAPES))
def test_min_cost_flow_scales_linearly(shape_name: str) -> None:
    """The exponent includes the step where the residual network leaves the CPU caches."""
    scaling = measure_scaling(_prepare(SHAPES[shape_name]), start_size=START_SIZES.get(shape_name, START_SIZE))
    assert_scales_linearly(f"flow/min_cost_flow/{shape_name}", scaling)


def test_flow_over_long_distances_is_superlinear_on_a_narrow_lattice() -> None:
    """Known superlinear: the farther all flow has to travel, the more price updates it takes.

    Proves that the time grows faster than any case this tier calls linear and not worse than its ratchet limit.
    One random instance fitted anything from 1.36 to 1.64, depending on the start size, so a call solves five.
    """

    def prepare(size: int) -> Callable[[], object]:
        solvers = [flow_shapes.narrow_lattice(size, seed).solver() for seed in range(5)]
        return lambda: [solve() for solve in solvers]

    assert_scales_superlinearly("flow/min_cost_flow/narrow_lattice", measure_scaling(prepare, start_size=2_000))
