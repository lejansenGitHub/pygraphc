"""Runs the cases of `planar_embedding`: small graphs with their faces, each drawn and explained in its file."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pytest
import yaml

from pygraphc import PlanarEmbedding, planar_embedding

CASES = {path.stem: path for path in sorted((Path(__file__).parent / "cases").glob("planar-*.yaml"))}

NODE_ID_OFFSET = 1000
"""Node id of a node: its index plus this, so a node id is never mistaken for an index."""

Point = tuple[float, float]


@pytest.mark.parametrize("case_id", list(CASES))
def test_case(case_id: str) -> None:
    """The embedding is None exactly for a graph that is not planar, and its faces are the expected ones."""
    # --- Input ---
    case = yaml.safe_load(CASES[case_id].read_text())
    edges = case["graph"]["edges"]
    node_id = {node["id"]: NODE_ID_OFFSET + index for index, node in enumerate(case["graph"]["nodes"])}

    # --- Execution ---
    embedding = planar_embedding(
        list(node_id.values()), [(node_id[edge["from"]], node_id[edge["to"]]) for edge in edges]
    )

    # --- Assert ---
    assert (embedding is not None) == case["expected"]["planar"]
    if embedding is None:
        return
    faces = sorted(sorted(edges[terminal // 2]["id"] for terminal in face) for face in _faces(embedding))
    if "faces" in case["expected"]:
        assert faces == sorted(sorted(face) for face in case["expected"]["faces"])
    else:
        assert sorted(len(face) for face in faces) == case["expected"]["face_lengths"]


@pytest.mark.parametrize("case_id", list(CASES))
def test_drawing_of_the_case_shows_what_it_says(case_id: str) -> None:
    """Drawn with straight edges at its positions, a planar case has no crossing and any other has one."""
    # --- Input ---
    case = yaml.safe_load(CASES[case_id].read_text())
    position = {node["id"]: (node["x"], node["y"]) for node in case["graph"]["nodes"] if "x" in node}
    if not position:
        return
    lines = [(position[edge["from"]], position[edge["to"]]) for edge in case["graph"]["edges"]]

    # --- Execution ---
    crossings = [pair for pair in combinations(lines, 2) if _cross(*pair)]

    # --- Assert ---
    assert bool(crossings) != case["expected"]["planar"]


def _faces(embedding: PlanarEmbedding) -> list[list[int]]:
    unvisited = {terminal for terminal, following in enumerate(embedding.next_terminal) if following >= 0}
    faces = []
    while unvisited:
        face = [unvisited.pop()]
        while (terminal := embedding.next_terminal[face[-1] ^ 1]) != face[0]:
            face.append(terminal)
        unvisited.difference_update(face)
        faces.append(face)
    return faces


def _cross(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    """Whether two straight edges cross inside both."""

    def side(start: Point, end: Point, point: Point) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])

    return (
        side(*first, second[0]) * side(*first, second[1]) < 0 and side(*second, first[0]) * side(*second, first[1]) < 0
    )
