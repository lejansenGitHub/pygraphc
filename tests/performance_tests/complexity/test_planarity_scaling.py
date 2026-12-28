"""The planar embedding must scale linearly along every shape axis.

A path grows the depth of the searches, a star, a wheel and two hubs the degree of
one node, a lattice and a maximal planar graph the constraints between back edges,
parallel edges the size of one bundle, self-loops the edges outside the simple graph. A
lattice with a few long edges is not planar and has to be found so.
"""

from collections.abc import Callable

import pytest

from performance_tests import shapes
from performance_tests.complexity.scaling import assert_scales_linearly, measure_scaling
from pygraphc import Graph

pytestmark = pytest.mark.performance

Shape = Callable[[int], tuple[list[int], list[tuple[int, int]]]]

PLANAR_SHAPES: dict[str, Shape] = {
    "path": shapes.path,
    "cycle": shapes.cycle,
    "star": shapes.star,
    "lattice": shapes.lattice,
    "ladder": shapes.ladder,
    "wheel": shapes.wheel,
    "two_hubs": shapes.two_hubs,
    "maximal_planar": shapes.maximal_planar,
    "parallel_edges": shapes.parallel_edges,
    "singletons": shapes.singletons,
}


@pytest.mark.parametrize("shape_name", list(PLANAR_SHAPES))
def test_planar_embedding_scales_linearly(shape_name: str) -> None:
    """Three searches, two counting sorts and one pass over the edges for what the simple graph leaves out."""

    def prepare(size: int) -> Callable[[], object]:
        graph = Graph(*PLANAR_SHAPES[shape_name](size))
        assert graph.planar_embedding() is not None
        return graph.planar_embedding

    assert_scales_linearly(f"planar_embedding/{shape_name}", measure_scaling(prepare))


def test_rejecting_a_sparse_graph_scales_linearly() -> None:
    """Too few edges for the quick rejection, so the second search has to find the contradiction."""

    def prepare(size: int) -> Callable[[], object]:
        graph = Graph(*shapes.lattice_with_long_edges(size))
        assert graph.planar_embedding() is None
        return graph.planar_embedding

    assert_scales_linearly("planar_embedding/lattice_with_long_edges", measure_scaling(prepare))
