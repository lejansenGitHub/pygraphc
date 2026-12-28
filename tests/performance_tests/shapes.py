"""Deterministic graph shapes for the performance tiers.

Each shape stresses one axis along which a superlinear implementation shows
up: a star the degree of one node, a path the depth of a traversal, singletons
the number of components, a lattice the number of cycles. Every generator
returns ``(node_ids, edges)`` and is seeded, so equal arguments give equal graphs.
"""

import random

Edges = list[tuple[int, int]]


def path(node_count: int) -> tuple[list[int], Edges]:
    """One chain ``0 - 1 - ... - n-1``: maximal depth, every edge a bridge."""
    return list(range(node_count)), [(node_id, node_id + 1) for node_id in range(node_count - 1)]


def cycle(node_count: int) -> tuple[list[int], Edges]:
    """The path closed by one edge: a single cycle through every node."""
    node_ids, edges = path(node_count)
    return node_ids, [*edges, (node_count - 1, 0)]


def star(node_count: int) -> tuple[list[int], Edges]:
    """Node 0 joined to every other node: one node of degree n-1."""
    return list(range(node_count)), [(0, node_id) for node_id in range(1, node_count)]


def singletons(node_count: int) -> tuple[list[int], Edges]:
    """n isolated nodes with one self-loop each, so the graph has edges: n components."""
    return list(range(node_count)), [(node_id, node_id) for node_id in range(node_count)]


def lattice(node_count: int) -> tuple[list[int], Edges]:
    """Square grid of about n nodes: many short cycles, no bridges inside."""
    width = max(2, round(node_count**0.5))
    edges: Edges = []
    for row in range(width):
        for column in range(width):
            node_id = row * width + column
            if column + 1 < width:
                edges.append((node_id, node_id + 1))
            if row + 1 < width:
                edges.append((node_id, node_id + width))
    return list(range(width * width)), edges


def ladder(node_count: int) -> tuple[list[int], Edges]:
    """Two rails of n/2 nodes, the even and the odd ones, joined by a rung at every step."""
    length = node_count // 2
    rungs = [(2 * step, 2 * step + 1) for step in range(length)]
    rails = [(node_id, node_id + 2) for node_id in range(2 * length - 2)]
    return list(range(2 * length)), rungs + rails


def wheel(node_count: int) -> tuple[list[int], Edges]:
    """Node 0 joined to every node of a cycle: one node of degree n-1 on n-1 cycles."""
    spokes = [(0, node_id) for node_id in range(1, node_count)]
    rim = [(node_id, node_id + 1) for node_id in range(1, node_count - 1)]
    return list(range(node_count)), [*spokes, *rim, (node_count - 1, 1)]


def two_hubs(node_count: int) -> tuple[list[int], Edges]:
    """Hubs 0 and 1 joined by (n - 2) two-paths through one middle node each: the complete bipartite graph K2,n-2."""
    middles = range(2, node_count)
    return list(range(node_count)), [edge for middle in middles for edge in ((0, middle), (middle, 1))]


def parallel_edges(edge_count: int) -> tuple[list[int], Edges]:
    """n edges between two nodes, every other one written the other way round."""
    return [0, 1], [(index % 2, 1 - index % 2) for index in range(edge_count)]


def maximal_planar(node_count: int, seed: int = 0) -> tuple[list[int], Edges]:
    """A random triangulation of the sphere, 3n - 6 edges, with node ids, edge order and directions shuffled.

    Every node after the third splits a random triangle; then one random edge
    per edge is flipped to the other diagonal of its two triangles, which leads
    away from the triangulations that splitting alone can reach.
    """
    rng = random.Random(seed)
    opposite_node: dict[tuple[int, int], int] = {}

    def add_triangle(first: int, second: int, third: int) -> None:
        opposite_node[first, second] = third
        opposite_node[second, third] = first
        opposite_node[third, first] = second

    # --- Split triangles ---
    triangles = [(0, 1, 2), (0, 2, 1)]
    for node_id in range(3, node_count):
        index = rng.randrange(len(triangles))
        first, second, third = triangles[index]
        triangles[index] = (first, second, node_id)
        triangles += [(second, third, node_id), (third, first, node_id)]
    for triangle in triangles:
        add_triangle(*triangle)

    # --- Flip edges ---
    edges = [edge for edge in opposite_node if edge[0] < edge[1]]
    for _ in range(len(edges)):
        index = rng.randrange(len(edges))
        first, second = edges[index]
        left, right = opposite_node[first, second], opposite_node[second, first]
        if (left, right) in opposite_node:
            continue
        del opposite_node[first, second], opposite_node[second, first]
        add_triangle(left, first, right)
        add_triangle(right, second, left)
        edges[index] = (left, right)

    # --- Shuffle ---
    node_ids = list(range(node_count))
    rng.shuffle(node_ids)
    rng.shuffle(edges)
    shuffled_edges = [(node_ids[first], node_ids[second])[:: rng.choice((1, -1))] for first, second in edges]
    return list(range(node_count)), shuffled_edges


def lattice_with_long_edges(node_count: int, long_edge_count: int = 5, seed: int = 0) -> tuple[list[int], Edges]:
    """A square grid plus a few random long edges: far below 3n - 6 edges and yet not planar."""
    rng = random.Random(seed)
    node_ids, edges = lattice(node_count)
    return node_ids, edges + [(rng.choice(node_ids), rng.choice(node_ids)) for _ in range(long_edge_count)]


def sparse_random(node_count: int, edges_per_node: float = 1.5, seed: int = 0) -> tuple[list[int], Edges]:
    """A spanning path plus random chords: one giant component, low average degree."""
    rng = random.Random(seed)
    node_ids, edges = path(node_count)
    chord_count = int(node_count * (edges_per_node - 1))
    edges += [(rng.randrange(node_count), rng.randrange(node_count)) for _ in range(chord_count)]
    return node_ids, edges


def tree_with_chords(node_count: int, seed: int = 0) -> tuple[list[int], Edges]:
    """A random tree from node 0, each node joined to one of the 50 before it, plus one random edge per 20 nodes."""
    rng = random.Random(seed)
    edges = [(rng.randrange(max(0, node_id - 50), node_id), node_id) for node_id in range(1, node_count)]
    edges += [(rng.randrange(node_count), rng.randrange(node_count)) for _ in range(node_count // 20)]
    return list(range(node_count)), edges


def directed_acyclic(node_count: int, edges_per_node: int = 3, seed: int = 0) -> tuple[list[int], Edges]:
    """Edges only from lower to higher id: a DAG with a spanning path."""
    rng = random.Random(seed)
    edges = [(node_id, node_id + 1) for node_id in range(node_count - 1)]
    for _ in range(node_count * (edges_per_node - 1)):
        first, second = rng.randrange(node_count), rng.randrange(node_count)
        if first != second:
            edges.append((min(first, second), max(first, second)))
    return list(range(node_count)), edges


TerminalEdges = list[tuple[int, ...]]


def wide_edge(node_count: int) -> tuple[list[int], TerminalEdges]:
    """One edge with a terminal at every node: the number of terminals of a single edge grows."""
    return list(range(node_count)), [tuple(range(node_count))]


def terminal_chain(node_count: int) -> tuple[list[int], TerminalEdges]:
    """Three-terminal edges (2k, 2k + 1, 2k + 2) chained through their last terminal: depth in multi-terminal edges."""
    return list(range(node_count)), [(node_id, node_id + 1, node_id + 2) for node_id in range(0, node_count - 2, 2)]


def random_terminals(node_count: int, seed: int = 0) -> tuple[list[int], TerminalEdges]:
    """A spanning path of two-terminal edges plus random edges with two to four terminals."""
    rng = random.Random(seed)
    node_ids, edges = path(node_count)
    terminal_edges: TerminalEdges = list(edges)
    terminal_edges += [
        tuple(rng.randrange(node_count) for _ in range(rng.randint(2, 4))) for _ in range(node_count // 2)
    ]
    return node_ids, terminal_edges
