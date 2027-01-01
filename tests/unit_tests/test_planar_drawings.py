"""Checks the drawings of the `planar_embedding` cases against what the cases say."""

from __future__ import annotations

from itertools import combinations

import pytest
import yaml
from adapter import CASES, read_case

Point = tuple[float, float]
PLANAR_CASE_NAMES = [
    path.stem
    for path in sorted(CASES.glob("*.yaml"))
    if yaml.safe_load(path.read_text())["function"] == "planar_embedding"
]


@pytest.mark.parametrize("case_name", PLANAR_CASE_NAMES)
def test_drawing_of_the_case_shows_what_it_says(case_name: str) -> None:
    """Drawn with straight edges at its positions, a planar case has no crossing and any other has one."""
    # --- Input ---
    case = read_case(case_name)
    position = {node["id"]: (node["x"], node["y"]) for node in case["graph"]["nodes"]}
    lines = [(position[edge["terminals"][0]], position[edge["terminals"][1]]) for edge in case["graph"]["edges"]]

    # --- Execution ---
    crossings = [pair for pair in combinations(lines, 2) if _cross(*pair)]

    # --- Assert ---
    assert bool(crossings) != case["expected"]["planar"]


def _cross(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    """Whether two straight edges cross inside both."""

    def side(start: Point, end: Point, point: Point) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])

    return (
        side(*first, second[0]) * side(*first, second[1]) < 0 and side(*second, first[0]) * side(*second, first[1]) < 0
    )
