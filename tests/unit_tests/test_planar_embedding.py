"""Tests for ``planar_embedding`` on ``Graph`` and ``GraphView``.

Every planar answer is checked by ``assert_planar_drawing``, which proves the
embedding planar without trusting the algorithm. An answer of None is checked on
graphs known not to be planar here, and against networkx in
``test_networkx_differential.py``.
"""

import itertools
import random
import subprocess
import sys
from array import array

import pytest
from planarity_certificate import Edges, assert_planar_drawing, faces_of, rotation_at

from pygraphc import Graph, PlanarEmbedding, planar_embedding

K5: Edges = list(itertools.combinations(range(5), 2))
K33: Edges = list(itertools.product(range(3), range(3, 6)))
PETERSEN: Edges = [
    *((node_id, (node_id + 1) % 5) for node_id in range(5)),
    *((node_id, node_id + 5) for node_id in range(5)),
    *((node_id + 5, (node_id + 2) % 5 + 5) for node_id in range(5)),
]


def _cycle(node_ids: list[int]) -> Edges:
    return list(itertools.pairwise([*node_ids, node_ids[0]]))


def _wheel(rim_length: int) -> Edges:
    rim = list(range(1, rim_length + 1))
    return [*((0, node_id) for node_id in rim), *_cycle(rim)]


def _grid(width: int) -> Edges:
    cells = list(itertools.product(range(width), range(width)))
    to_the_right = [(row * width + column, row * width + column + 1) for row, column in cells if column + 1 < width]
    downwards = [(row * width + column, (row + 1) * width + column) for row, column in cells if row + 1 < width]
    return to_the_right + downwards


def _subdivided(edges: Edges, inner_node_count: int) -> Edges:
    """Every edge replaced by a path over new nodes."""
    next_node_id = 1 + max(max(edge) for edge in edges)
    result: Edges = []
    for first, second in edges:
        inner = list(range(next_node_id, next_node_id + inner_node_count))
        next_node_id += inner_node_count
        result += itertools.pairwise([first, *inner, second])
    return result


def _node_ids(edges: Edges) -> list[int]:
    return list(range(1 + max(max(edge) for edge in edges)))


def test_the_certificate_rejects_a_rotation_system_with_crossings() -> None:
    """Turning the order around at one node of K4 leaves every terminal in place but no planar drawing."""
    edges = list(itertools.combinations(range(4), 2))
    embedding = Graph(list(range(4)), edges).planar_embedding()
    assert embedding is not None
    next_terminals = embedding.next_terminal.tolist()
    rotation = rotation_at(embedding, 0, 3)
    for terminal, following in itertools.pairwise([*rotation, rotation[0]]):
        next_terminals[following] = terminal
    crossed = PlanarEmbedding(embedding.start_terminal, memoryview(array("i", next_terminals)))

    # --- Assert ---
    assert_planar_drawing(embedding, list(range(4)), edges)
    with pytest.raises(AssertionError):
        assert_planar_drawing(crossed, list(range(4)), edges)


# ── Planar graphs ──

PLANAR_GRAPHS: dict[str, tuple[list[int], Edges]] = {
    "empty": ([], []),
    "single_node": ([7], []),
    "isolated_nodes": ([7, 3, 5], []),
    "single_edge": ([0, 1], [(0, 1)]),
    "path": (list(range(6)), list(itertools.pairwise(range(6)))),
    "cycle": (list(range(6)), _cycle(list(range(6)))),
    "tree": (list(range(8)), [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (3, 6), (6, 7)]),
    "k4": (list(range(4)), list(itertools.combinations(range(4), 2))),
    "k2_6": (list(range(8)), list(itertools.product(range(2), range(2, 8)))),
    "wheel": (list(range(8)), _wheel(7)),
    "grid": (list(range(25)), _grid(5)),
    "two_cycles_and_an_isolated_node": (list(range(8)), _cycle([0, 1, 2]) + _cycle([3, 4, 5, 6])),
    "blocks_at_a_cut_node": (list(range(9)), _cycle([0, 1, 2, 3]) + [(0, 2)] + _cycle([0, 4, 5]) + _cycle([0, 6, 7])),
}


@pytest.mark.parametrize("graph_name", list(PLANAR_GRAPHS))
def test_planar_graphs_get_a_planar_drawing(graph_name: str) -> None:
    """Trees, cycles, dense planar graphs and disconnected ones are all drawn without a crossing."""
    node_ids, edges = PLANAR_GRAPHS[graph_name]

    embedding = Graph(node_ids, edges).planar_embedding()

    assert_planar_drawing(embedding, node_ids, edges)


def test_faces_of_a_cube() -> None:
    """A cube has one planar drawing up to reflection, so its faces are known: six of four edges each."""
    # --- Input ---
    # Nodes are the corners as three bits; an edge changes one bit.
    edges = [(corner, corner ^ bit) for corner in range(8) for bit in (1, 2, 4) if not corner & bit]

    embedding = Graph(list(range(8)), edges).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, list(range(8)), edges)
    nodes_of_faces = {
        frozenset(edges[terminal // 2][terminal % 2] for terminal in face) for face in faces_of(embedding)
    }
    assert nodes_of_faces == {
        frozenset(corner for corner in range(8) if bool(corner & bit) == is_set)
        for bit in (1, 2, 4)
        for is_set in (False, True)
    }


# ── Graphs that are not planar ──


@pytest.mark.parametrize(
    "edges",
    [K5, K33, PETERSEN, _subdivided(K5, 3), _subdivided(K33, 3), list(itertools.combinations(range(9), 2))],
    ids=["k5", "k33", "petersen", "subdivided_k5", "subdivided_k33", "k9"],
)
def test_graphs_with_a_kuratowski_subgraph_have_no_embedding(edges: Edges) -> None:
    """Not being planar is an answer, None, both when the edge count gives it away and when only the search does."""
    assert Graph(_node_ids(edges), edges).planar_embedding() is None


def test_one_component_that_is_not_planar_decides_for_the_whole_graph() -> None:
    """The search goes on through all components: a planar one before or after K3,3 does not hide it."""
    shifted_k33 = [(first + 10, second + 10) for first, second in K33]
    planar_component = _grid(3)

    # --- Assert ---
    assert Graph(list(range(16)), planar_component + shifted_k33).planar_embedding() is None
    assert Graph(list(range(15, -1, -1)), planar_component + shifted_k33).planar_embedding() is None


# ── Parallel edges and self-loops ──


def test_parallel_edges_bound_empty_faces() -> None:
    """Four parallel edges in both directions: three faces of two edges between them, one more outside."""
    edges = [(0, 1), (1, 0), (1, 0), (0, 1)]

    embedding = Graph([0, 1], edges).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, [0, 1], edges)
    assert [len(face) for face in faces_of(embedding)] == [2, 2, 2, 2]


def test_parallel_edges_stay_together_between_other_edges_and_self_loops() -> None:
    """Each bundle of k parallel edges bounds k - 1 faces of two edges, whatever else is at its nodes."""
    edges = [(0, 0), (0, 1), (1, 1), (1, 2), (1, 0), (2, 0), (0, 1), (2, 1), (0, 0)]

    embedding = Graph([0, 1, 2], edges).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, [0, 1, 2], edges)
    faces_of_two = [{terminal // 2 for terminal in face} for face in faces_of(embedding) if len(face) == 2]
    assert sum(bundle <= {1, 4, 6} for bundle in faces_of_two) == 2
    assert sum(bundle <= {3, 7} for bundle in faces_of_two) == 1


def test_self_loops_have_neighboring_terminals() -> None:
    """Several self-loops at one node, one at an isolated node: each encloses a face of its own."""
    edges = [(0, 0), (0, 1), (0, 0), (2, 2), (0, 0)]

    embedding = Graph([0, 1, 2], edges).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, [0, 1, 2], edges)
    for loop in (0, 2, 3, 4):
        assert embedding.next_terminal[2 * loop] == 2 * loop + 1
        assert [2 * loop + 1] in faces_of(embedding)
    assert rotation_at(embedding, 2, 2) == [6, 7]


def test_parallel_edges_and_self_loops_do_not_count_towards_the_edge_limit() -> None:
    """The quick rejection by 3n - 6 edges holds for simple graphs only."""
    edges = list(itertools.combinations(range(4), 2)) * 5 + [(node_id, node_id) for node_id in range(4)] * 5
    rejected_edges = K33 * 3 + [(0, 0)]

    assert_planar_drawing(Graph([0, 1, 2, 3], edges).planar_embedding(), [0, 1, 2, 3], edges)
    assert Graph(list(range(6)), rejected_edges).planar_embedding() is None


# ── Views ──


@pytest.mark.parametrize("excluded_edge", range(len(K5)))
def test_k5_without_any_edge_is_planar(excluded_edge: int) -> None:
    """A masked edge neither counts nor appears in the embedding."""
    view = Graph(list(range(5)), K5).without_edges([excluded_edge])

    assert_planar_drawing(view.planar_embedding(), list(range(5)), K5, excluded_edges=[excluded_edge])


def test_k5_without_a_node_is_planar() -> None:
    """An excluded node takes its edges with it and has no terminal."""
    embedding = Graph(list(range(5)), K5).without_nodes([2]).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, list(range(5)), K5, excluded_nodes=[2])
    assert embedding.start_terminal[2] == -1


def test_an_edge_with_a_masked_terminal_is_left_out() -> None:
    """An edge with one active terminal joins nothing, so it is no edge of the drawing either."""
    embedding = Graph(list(range(6)), K33).without_terminals([(4, 1)]).planar_embedding()

    assert_planar_drawing(embedding, list(range(6)), K33, excluded_edges=[4])


def test_masking_every_parallel_edge_but_one_keeps_that_one() -> None:
    """The edge that stands for its parallels is chosen among the unmasked ones."""
    edges = [(0, 1), (1, 0), (0, 1)]

    embedding = Graph([0, 1], edges).without_edges([0, 2]).planar_embedding()

    # --- Assert ---
    assert_planar_drawing(embedding, [0, 1], edges, excluded_edges=[0, 2])
    assert embedding.start_terminal.tolist() == [3, 2]


def test_views_of_random_multigraphs_get_a_planar_drawing() -> None:
    """All three masks at once, with ids that are no indices, agree with the graph built without what they exclude."""
    rng = random.Random(5)
    planar_count = 0
    for _ in range(500):
        node_ids = rng.sample(range(1000), 12)
        edges = [(rng.choice(node_ids), rng.choice(node_ids)) for _ in range(32)]
        excluded_edges = set(rng.sample(range(32), 4))
        half_masked_edges = set(rng.sample(range(32), 2))
        excluded_nodes = {rng.choice(node_ids)}
        view = (
            Graph(node_ids, edges)
            .without_edges(excluded_edges)
            .without_terminals([(edge_index, rng.randrange(2)) for edge_index in half_masked_edges])
            .without_nodes(excluded_nodes)
        )
        left_out = excluded_edges | half_masked_edges
        kept = [edge for index, edge in enumerate(edges) if index not in left_out and not set(edge) & excluded_nodes]

        embedding = view.planar_embedding()

        # --- Assert ---
        assert (embedding is None) == (Graph(node_ids, kept).planar_embedding() is None)
        if embedding is not None:
            planar_count += 1
            assert_planar_drawing(embedding, node_ids, edges, left_out, excluded_nodes)
    assert 100 < planar_count < 400


# ── Contract ──


def test_module_function_returns_the_embedding_of_the_graph() -> None:
    """The free function is shorthand for a graph parsed once."""
    embedding = planar_embedding([10, 20, 30], _cycle([10, 20, 30]))

    # --- Assert ---
    assert isinstance(embedding, PlanarEmbedding)
    assert_planar_drawing(embedding, [10, 20, 30], _cycle([10, 20, 30]))
    assert planar_embedding(list(range(5)), K5) is None


def test_the_embedding_is_the_same_in_another_process() -> None:
    """Nothing depends on hashing or addresses, so a caller may store what it derives from an embedding."""
    program = (
        "from pygraphc import planar_embedding\n"
        f"embedding = planar_embedding(list(range(25)), {_grid(5)!r})\n"
        "print(embedding.start_terminal.tolist(), embedding.next_terminal.tolist())"
    )
    embedding = planar_embedding(list(range(25)), _grid(5))

    outputs = {
        subprocess.run(
            [sys.executable, "-c", program], env={"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True
        ).stdout.strip()
        for seed in ("1", "2")
    }

    # --- Assert ---
    assert embedding is not None
    assert outputs == {f"{embedding.start_terminal.tolist()} {embedding.next_terminal.tolist()}"}


def test_a_deep_graph_does_not_exhaust_the_stack() -> None:
    """A cycle of 300,000 nodes is as deep as it is long; the searches keep their own stack."""
    node_count = 300_000

    embedding = Graph(list(range(node_count)), _cycle(list(range(node_count)))).planar_embedding()

    assert embedding is not None
    assert len(faces_of(embedding)) == 2


def test_directed_graphs_are_refused() -> None:
    """Planarity is a property of the undirected graph; as elsewhere, the caller says so by building one."""
    graph = Graph([0, 1], [(0, 1)], directed=True)

    # --- Assert ---
    with pytest.raises(TypeError, match="planar_embedding is not defined for directed graphs"):
        graph.planar_embedding()
    with pytest.raises(TypeError, match="planar_embedding is not defined for directed graphs"):
        graph.without_edges([0]).planar_embedding()


@pytest.mark.multi_terminal_edge_case
def test_multi_terminal_edges_are_refused() -> None:
    """What a drawing of an edge with three terminals is has not been decided, so the kernel does not answer."""
    graph = Graph([0, 1, 2], [(0, 1), (0, 1, 2)])

    # --- Assert ---
    with pytest.raises(NotImplementedError, match="multi-terminal edges"):
        graph.planar_embedding()
    with pytest.raises(NotImplementedError, match="multi-terminal edges"):
        graph.without_edges([1]).planar_embedding()
