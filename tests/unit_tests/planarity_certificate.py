"""A proof that a rotation system is a planar drawing, independent of the algorithm that found it."""

from collections.abc import Collection

from pygraphc import PlanarEmbedding

Edges = list[tuple[int, int]]


def faces_of(embedding: PlanarEmbedding) -> list[list[int]]:
    """The faces beside the embedded edges, each as the terminals its boundary leaves a node by."""
    next_terminal = embedding.next_terminal.tolist()
    unvisited = [following >= 0 for following in next_terminal]
    faces = []
    for start in range(len(next_terminal)):
        face = []
        terminal = start
        while unvisited[terminal]:
            unvisited[terminal] = False
            face.append(terminal)
            terminal = next_terminal[terminal ^ 1]
        if face:
            faces.append(face)
    return faces


def rotation_at(embedding: PlanarEmbedding, node_index: int, terminal_limit: int) -> list[int]:
    """The terminals around a node in cyclic order; more than ``terminal_limit`` of them is a broken cycle."""
    start = embedding.start_terminal[node_index]
    if start < 0:
        return []
    rotation = [start]
    while (terminal := embedding.next_terminal[rotation[-1]]) != start:
        rotation.append(terminal)
        assert len(rotation) <= terminal_limit, f"the terminals at node index {node_index} form no cycle"
    return rotation


def _connected_components(node_ids: Collection[int], edges: Edges) -> dict[int, set[int]]:
    """The component of every node, found by merging sets, so that no code of the library is involved."""
    component_by_node_id = {node_id: {node_id} for node_id in node_ids}
    for first, second in edges:
        smaller, larger = sorted((component_by_node_id[first], component_by_node_id[second]), key=len)
        if smaller is not larger:
            larger |= smaller
            component_by_node_id.update(dict.fromkeys(smaller, larger))
    return component_by_node_id


def assert_planar_drawing(
    embedding: PlanarEmbedding | None,
    node_ids: list[int],
    edges: Edges,
    excluded_edges: Collection[int] = (),
    excluded_nodes: Collection[int] = (),
) -> None:
    """Every terminal lies once at its node, and the faces satisfy Euler's formula n - m + f = 1 + c.

    A rotation system describes a drawing on a surface with one genus per component, and
    each handle lowers n - m + f by two. So the sum only fits if every component lies in the plane.
    """
    assert embedding is not None, "a planar graph was found not to be planar"
    kept_edges = {
        index: edge
        for index, edge in enumerate(edges)
        if index not in excluded_edges and not set(edge) & set(excluded_nodes)
    }

    # --- Every terminal once, at its node ---
    terminals_by_node_id: dict[int, list[int]] = {node_id: [] for node_id in node_ids}
    for index, (first, second) in kept_edges.items():
        terminals_by_node_id[first].append(2 * index)
        terminals_by_node_id[second].append(2 * index + 1)
    assert len(embedding.start_terminal) == len(node_ids)
    assert len(embedding.next_terminal) == 2 * len(edges)
    for node_index, node_id in enumerate(node_ids):
        assert sorted(rotation_at(embedding, node_index, 2 * len(edges))) == sorted(terminals_by_node_id[node_id])
    for index in set(range(len(edges))) - set(kept_edges):
        assert embedding.next_terminal[2 * index] == embedding.next_terminal[2 * index + 1] == -1

    # --- Euler's formula ---
    kept_node_ids = [node_id for node_id in node_ids if node_id not in excluded_nodes]
    component_by_node_id = _connected_components(kept_node_ids, list(kept_edges.values()))
    component_count = len({id(component) for component in component_by_node_id.values()})
    drawn_component_count = len({id(component_by_node_id[first]) for first, _second in kept_edges.values()})
    # Every drawn component counts the outer face as its own, and without one there is still the empty plane.
    face_count = len(faces_of(embedding)) - drawn_component_count + 1
    assert len(kept_node_ids) - len(kept_edges) + face_count == 1 + component_count
