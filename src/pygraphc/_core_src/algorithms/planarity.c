/* The left-right planarity test: orientation, left-right partition, embedding; each one depth-first search. */
#include "planarity.h"

/*
 * An edge of the simple graph, directed as the first search passes it. Its nodes are
 * named by their place in the order that search reaches them in, so that the later
 * searches read their arrays almost front to back.
 */
typedef struct {
    int source;
    int target;
    int terminal;       /* the terminal at the source; terminal ^ 1 is the one at the target */
    int lowpoint;       /* height of the lowest return point, the height of the source if there is none */
    int nesting_depth;  /* twice the lowpoint, plus 1 with a second return point below the source (chordal) */
    int is_tree_edge;
} OrientedEdge;

/* The oriented edges, those out of one node adjacent and by nesting depth. An edge is named by its position. */
typedef struct {
    int node_count;
    int edge_count;
    OrientedEdge *edges;
    int *out_offsets;   /* node_count + 1: the edges out of a node */
    int *parent_edges;  /* node_count: the tree edge into a node, -1 at a root */
    int *node_indices;  /* node_count: the index of a node in the input */
} OrientedGraph;

/* Return edges that lie on one side, linked by their references from the highest to the lowest; -1 when empty. */
typedef struct {
    int high;
    int low;
} Interval;

/* Two intervals that lie on different sides. */
typedef struct {
    Interval left;
    Interval right;
} ConflictPair;

/* The left-right partition while it is built. */
typedef struct {
    const OrientedEdge *edges;
    int *references;      /* the edge relative to which the side of an edge is given, -1 when it is absolute */
    int8_t *sides;        /* 1 right or the side of the reference, -1 left or the opposite side */
    ConflictPair *pairs;  /* stack */
    int pair_count;
} LeftRightPartition;

static const Interval EMPTY_INTERVAL = {-1, -1};

static void *allocate(size_t count, size_t size) {
    void *memory = malloc((count > 0 ? count : 1) * size);
    if (!memory) PyErr_NoMemory();
    return memory;
}

static inline int smaller(int first, int second) { return first < second ? first : second; }

/* ── The simple graph: one representative per bundle of parallel edges ── */

/*
 * representatives[e] is the lowest edge parallel to e, e itself for a self-loop, and
 * -1 for an edge that is masked or at a masked node. The scan of a node keeps, per neighbor,
 * the first slot that led there; slots only grow, so a slot of an earlier scan is
 * recognised without a reset. *simple_edge_count is the number of representatives
 * that are no self-loops. Returns 1, 0 as soon as they are too many for a planar
 * graph, or -1 with MemoryError set.
 */
static int choose_representatives(const GraphContext *graph, const uint8_t *two_terminal_edges, const uint8_t *node_mask,
                                  int *representatives, int *simple_edge_count) {
    const AdjacencyList *adjacency = &graph->adjacency;
    int node_count = graph->node_ids.node_count;
    Py_ssize_t unmasked_nodes = 0;
    for (int node = 0; node < node_count; node++) unmasked_nodes += !(node_mask && node_mask[node]);
    Py_ssize_t planar_limit = unmasked_nodes > 2 ? 3 * unmasked_nodes - 6 : 1;

    int *first_slots = (int *)allocate((size_t)node_count, sizeof(int));
    if (!first_slots) return -1;
    memset(first_slots, -1, (size_t)node_count * sizeof(int));
    memset(representatives, -1, (size_t)graph->node_ids.edges.edge_count * sizeof(int));
    int simple_edges = 0;
    for (int node = 0; node < node_count && simple_edges <= planar_limit; node++) {
        if (node_mask && node_mask[node]) continue;
        for (int slot = adjacency->offset[node]; slot < adjacency->offset[node + 1]; slot++) {
            int neighbor = adjacency->neighbors[slot], edge = adjacency->edge_indices[slot];
            if (neighbor < node || (node_mask && node_mask[neighbor])) continue;
            if (two_terminal_edges && two_terminal_edges[edge]) continue;
            if (neighbor == node) { representatives[edge] = edge; continue; }
            if (first_slots[neighbor] >= adjacency->offset[node]) {
                representatives[edge] = adjacency->edge_indices[first_slots[neighbor]];
                continue;
            }
            first_slots[neighbor] = slot;
            representatives[edge] = edge;
            if (++simple_edges > planar_limit) break;
        }
    }
    free(first_slots);
    *simple_edge_count = simple_edges;
    return simple_edges <= planar_limit;
}

/* ── Phase 1: orientation ── */

/* What the first search knows of a node; the lowpoints are those of its parent edge. */
typedef struct {
    int next_slot;
    int parent;
    int parent_terminal;   /* the terminal of the parent edge at the parent */
    int place;             /* in the order the search reaches the nodes in */
    int height;            /* above the root, -1 while not reached */
    int lowpoint;
    int second_lowpoint;
} SearchNode;

/* Record an edge whose lowpoints are final and pass them on to the parent edge of its source. */
static inline void finish_edge(OrientedEdge *finished_edge, SearchNode *source, const SearchNode *target, int terminal,
                               int lowpoint, int second_lowpoint, int is_tree_edge) {
    int nesting_depth = 2 * lowpoint + (second_lowpoint < source->height);
    *finished_edge = (OrientedEdge){source->place, target->place, terminal, lowpoint, nesting_depth, is_tree_edge};
    if (lowpoint < source->lowpoint) {
        source->second_lowpoint = smaller(source->lowpoint, second_lowpoint);
        source->lowpoint = lowpoint;
    } else {
        int next_lowpoint = lowpoint > source->lowpoint ? lowpoint : second_lowpoint;
        source->second_lowpoint = smaller(source->second_lowpoint, next_lowpoint);
    }
}

/*
 * Algorithm 2: a depth-first search over the representatives that writes every one
 * of them, oriented, to finished_edges and the nodes in the order reached to
 * node_indices. In a simple graph an edge to a node reached before is a back edge
 * when that node lies lower and is not the parent; every other one has been
 * oriented from its far end. Returns 1, or -1 with MemoryError set.
 */
static int orient_edges(const GraphContext *graph, const int *representatives, OrientedEdge *finished_edges,
                        int *node_indices) {
    const AdjacencyList *adjacency = &graph->adjacency;
    const EdgeList *edges = &graph->node_ids.edges;
    int node_count = graph->node_ids.node_count, reached = 0;
    SearchNode *nodes = (SearchNode *)allocate((size_t)node_count, sizeof(SearchNode));
    if (!nodes) return -1;
    for (int node = 0; node < node_count; node++) nodes[node].height = -1;

    for (int root = 0; root < node_count; root++) {
        if (nodes[root].height >= 0) continue;
        nodes[root] = (SearchNode){adjacency->offset[root], -1, -1, reached, 0, 0, 0};
        node_indices[reached++] = root;
        int node = root;
        while (node >= 0) {
            SearchNode *current = &nodes[node];
            if (current->next_slot == adjacency->offset[node + 1]) {
                if (current->parent >= 0)
                    finish_edge(finished_edges++, &nodes[current->parent], current, current->parent_terminal,
                                current->lowpoint, current->second_lowpoint, 1);
                node = current->parent;
                continue;
            }
            int slot = current->next_slot++;
            int edge = adjacency->edge_indices[slot], neighbor = adjacency->neighbors[slot];
            SearchNode *reaches = &nodes[neighbor];
            if (reaches->height >= current->height || neighbor == current->parent) continue;
            if (representatives[edge] != edge) continue;
            int terminal = 2 * edge + (EDGE_FIRST_ENDPOINT(edges, edge) != node);
            if (reaches->height >= 0) {
                finish_edge(finished_edges++, current, reaches, terminal, reaches->height, current->height, 0);
                continue;
            }
            *reaches = (SearchNode){adjacency->offset[neighbor], node, terminal, reached, current->height + 1,
                                    current->height, current->height};
            node_indices[reached++] = neighbor;
            node = neighbor;
        }
    }
    free(nodes);
    return 1;
}

/*
 * Fill the oriented graph from its edges in any order: a counting sort by nesting
 * depth, then a stable one by source. Returns 1, or -1 with MemoryError set.
 */
static int sort_by_nesting_depth(const OrientedEdge *finished_edges, OrientedGraph *oriented) {
    size_t node_count = (size_t)oriented->node_count, edge_count = (size_t)oriented->edge_count;
    int *depth_offsets = (int *)calloc(2 * node_count + 1, sizeof(int));
    int *by_depth = (int *)malloc((edge_count > 0 ? edge_count : 1) * sizeof(int));
    if (!depth_offsets || !by_depth) { free(depth_offsets); free(by_depth); PyErr_NoMemory(); return -1; }

    int *out_offsets = oriented->out_offsets;
    memset(out_offsets, 0, (node_count + 1) * sizeof(int));
    memset(oriented->parent_edges, -1, node_count * sizeof(int));
    for (size_t edge = 0; edge < edge_count; edge++) {
        depth_offsets[finished_edges[edge].nesting_depth + 1]++;
        out_offsets[finished_edges[edge].source + 1]++;
    }
    for (size_t depth = 0; depth < 2 * node_count; depth++) depth_offsets[depth + 1] += depth_offsets[depth];
    for (size_t node = 0; node < node_count; node++) out_offsets[node + 1] += out_offsets[node];
    for (size_t edge = 0; edge < edge_count; edge++)
        by_depth[depth_offsets[finished_edges[edge].nesting_depth]++] = (int)edge;

    int *next_positions = depth_offsets;
    memcpy(next_positions, out_offsets, node_count * sizeof(int));
    for (size_t rank = 0; rank < edge_count; rank++) {
        const OrientedEdge *edge = &finished_edges[by_depth[rank]];
        int position = next_positions[edge->source]++;
        oriented->edges[position] = *edge;
        if (edge->is_tree_edge) oriented->parent_edges[edge->target] = position;
    }
    free(depth_offsets);
    free(by_depth);
    return 1;
}

/* ── Phase 2: left-right partition ── */

static inline int is_empty(Interval interval) { return interval.low < 0; }

/* Whether an interval holds a return edge that ends above the given lowpoint. */
static inline int ends_above(const LeftRightPartition *partition, Interval interval, int lowpoint) {
    return !is_empty(interval) && partition->edges[interval.high].lowpoint > lowpoint;
}

static inline void swap_sides(ConflictPair *pair) {
    Interval left = pair->left;
    pair->left = pair->right;
    pair->right = left;
}

/* Append a lower interval to the low end of an interval. */
static inline void append_interval(LeftRightPartition *partition, Interval *interval, Interval lower) {
    if (is_empty(lower)) return;
    if (is_empty(*interval)) interval->high = lower.high;
    else partition->references[interval->low] = lower.high;
    interval->low = lower.low;
}

/*
 * Algorithm 4: merge the pairs above stack_bottom, the return edges of an edge with
 * the given lowpoint, with those of the edges before it out of the same node. The new
 * ones all lie on one side, the earlier ones that end above the lowpoint on the other.
 * Return edges to the lowpoint of the parent edge follow the first of them,
 * lowpoint_edge, instead. Returns 0 when an earlier constraint rules that out.
 */
static int add_constraints(LeftRightPartition *partition, int lowpoint, int stack_bottom, int parent_lowpoint,
                           int lowpoint_edge) {
    ConflictPair merged = {EMPTY_INTERVAL, EMPTY_INTERVAL};
    while (partition->pair_count > stack_bottom) {
        ConflictPair pair = partition->pairs[--partition->pair_count];
        if (!is_empty(pair.left)) swap_sides(&pair);
        if (!is_empty(pair.left)) return 0;
        if (partition->edges[pair.right.low].lowpoint > parent_lowpoint)
            append_interval(partition, &merged.right, pair.right);
        else
            partition->references[pair.right.low] = lowpoint_edge;
    }
    while (partition->pair_count > 0) {
        ConflictPair pair = partition->pairs[partition->pair_count - 1];
        if (ends_above(partition, pair.right, lowpoint)) swap_sides(&pair);
        if (ends_above(partition, pair.right, lowpoint)) return 0;
        if (!ends_above(partition, pair.left, lowpoint)) break;
        partition->pair_count--;
        append_interval(partition, &merged.right, pair.right);
        append_interval(partition, &merged.left, pair.left);
    }
    if (!is_empty(merged.left) || !is_empty(merged.right)) partition->pairs[partition->pair_count++] = merged;
    return 1;
}

/* The lowest height a pair returns to. */
static inline int lowest_return(const LeftRightPartition *partition, const ConflictPair *pair) {
    if (is_empty(pair->left)) return partition->edges[pair->right.low].lowpoint;
    if (is_empty(pair->right)) return partition->edges[pair->left.low].lowpoint;
    return smaller(partition->edges[pair->left.low].lowpoint, partition->edges[pair->right.low].lowpoint);
}

/* Drop the edges that return to the given height; an interval left empty is placed opposite the other one. */
static inline void trim_interval(LeftRightPartition *partition, Interval *interval, Interval opposite, int height) {
    if (is_empty(*interval)) return;
    while (interval->high >= 0 && partition->edges[interval->high].lowpoint == height)
        interval->high = partition->references[interval->high];
    if (interval->high >= 0) return;
    partition->references[interval->low] = opposite.low;
    partition->sides[interval->low] = -1;
    interval->low = -1;
}

/* Algorithm 5: remove the back edges that return to the given height, that of the parent. */
static void trim_back_edges(LeftRightPartition *partition, int height) {
    while (partition->pair_count > 0) {
        ConflictPair *pair = &partition->pairs[partition->pair_count - 1];
        if (lowest_return(partition, pair) != height) {
            trim_interval(partition, &pair->left, pair->right, height);
            trim_interval(partition, &pair->right, pair->left, height);
            return;
        }
        if (!is_empty(pair->left)) partition->sides[pair->left.low] = -1;
        partition->pair_count--;
    }
}

/* The return edge that ends highest, in the top pair; there must be one. */
static inline int highest_return_edge(const LeftRightPartition *partition) {
    const ConflictPair *pair = &partition->pairs[partition->pair_count - 1];
    int left = pair->left.high, right = pair->right.high;
    if (right < 0) return left;
    return left >= 0 && partition->edges[left].lowpoint > partition->edges[right].lowpoint ? left : right;
}

/*
 * Algorithm 3: the second search, which visits the edges by nesting depth and merges
 * the constraints of each edge once everything above it is done. A node keeps, for
 * the edge being visited, the stack size before it and, for its parent edge, the
 * first return edge to the lowpoint. Returns 1, 0 when the graph is not planar, or
 * -1 with MemoryError set.
 */
static int partition_left_right(const OrientedGraph *oriented, LeftRightPartition *partition) {
    const OrientedEdge *edges = oriented->edges;
    const int *out_offsets = oriented->out_offsets, *parent_edges = oriented->parent_edges;
    size_t node_count = (size_t)oriented->node_count;
    int *scratch = (int *)allocate(3 * node_count, sizeof(int));
    if (!scratch) return -1;
    int *next_edges = scratch, *stack_bottoms = scratch + node_count, *lowpoint_edges = scratch + 2 * node_count;
    memcpy(next_edges, out_offsets, node_count * sizeof(int));

    for (int root = 0; root < (int)node_count; root++) {
        if (parent_edges[root] >= 0) continue;
        int node = root, height = 0;
        for (;;) {
            int edge = next_edges[node], lowpoint_edge = edge;
            if (edge < out_offsets[node + 1]) {
                stack_bottoms[node] = partition->pair_count;
                if (edges[edge].is_tree_edge) {
                    node = edges[edge].target;
                    height++;
                    continue;
                }
                partition->pairs[partition->pair_count++] = (ConflictPair){EMPTY_INTERVAL, {edge, edge}};
            } else {
                edge = parent_edges[node];
                if (edge < 0) break;
                lowpoint_edge = lowpoint_edges[node];
                node = edges[edge].source;
                height--;
                trim_back_edges(partition, height);
                if (edges[edge].lowpoint < height) partition->references[edge] = highest_return_edge(partition);
            }
            next_edges[node]++;
            if (edges[edge].lowpoint == height) continue;
            if (edge == out_offsets[node]) {
                lowpoint_edges[node] = lowpoint_edge;
            } else if (!add_constraints(partition, edges[edge].lowpoint, stack_bottoms[node],
                                        edges[parent_edges[node]].lowpoint, lowpoint_edges[node])) {
                free(scratch);
                return 0;
            }
        }
    }
    free(scratch);
    return 1;
}

/* Make every side absolute: walk each chain of references to its end, turning it round, and multiply on the way back. */
static void resolve_sides(LeftRightPartition *partition, int edge_count) {
    int *references = partition->references;
    int8_t *sides = partition->sides;
    for (int edge = 0; edge < edge_count; edge++) {
        int previous = -1, current = edge;
        while (references[current] >= 0) {
            int reference = references[current];
            references[current] = previous;
            previous = current;
            current = reference;
        }
        int8_t side = sides[current];
        while (previous >= 0) {
            int next = references[previous];
            references[previous] = -1;
            side = sides[previous] = (int8_t)(side * sides[previous]);
            previous = next;
        }
    }
}

/* ── Phase 3: embedding ── */

/* The cyclic orders of the terminals around the nodes, linked both ways. */
typedef struct {
    int32_t *start_terminals;
    int32_t *next_terminals;
    int32_t *previous_terminals;
} Rotation;

static inline void insert_after(Rotation *rotation, int anchor, int terminal) {
    int next = rotation->next_terminals[anchor];
    rotation->next_terminals[anchor] = terminal;
    rotation->next_terminals[terminal] = next;
    rotation->previous_terminals[next] = terminal;
    rotation->previous_terminals[terminal] = anchor;
}

static inline void insert_before(Rotation *rotation, int anchor, int terminal) {
    insert_after(rotation, rotation->previous_terminals[anchor], terminal);
}

/* Insert a terminal as the last one at a node, or as its only one. */
static inline void append_terminal(Rotation *rotation, int node, int terminal) {
    if (rotation->start_terminals[node] >= 0) {
        insert_before(rotation, rotation->start_terminals[node], terminal);
        return;
    }
    rotation->start_terminals[node] = terminal;
    rotation->next_terminals[terminal] = rotation->previous_terminals[terminal] = terminal;
}

/*
 * The edges out of each node as they lie around it: the left ones by falling, then the
 * right ones by rising nesting depth. Each node starts with its parent edge.
 */
static void order_outgoing_edges(const OrientedGraph *oriented, const int8_t *sides, int *ordered_edges,
                                 Rotation *rotation) {
    const OrientedEdge *edges = oriented->edges;
    int position = 0;
    for (int node = 0; node < oriented->node_count; node++) {
        int node_index = oriented->node_indices[node];
        int first = oriented->out_offsets[node], end = oriented->out_offsets[node + 1];
        for (int edge = end - 1; edge >= first; edge--)
            if (sides[edge] < 0) ordered_edges[position++] = edge;
        for (int edge = first; edge < end; edge++)
            if (sides[edge] > 0) ordered_edges[position++] = edge;
        if (oriented->parent_edges[node] >= 0)
            append_terminal(rotation, node_index, edges[oriented->parent_edges[node]].terminal ^ 1);
        for (int ordered = first; ordered < end; ordered++)
            append_terminal(rotation, node_index, edges[ordered_edges[ordered]].terminal);
    }
}

/*
 * Algorithm 6: the third search, which visits the edges as they lie around the nodes
 * and places every back edge at its target next to the tree edge it came up through:
 * right ones directly after it, left ones before those already placed. Returns 1, or
 * -1 with MemoryError set.
 */
static int place_back_edges(const OrientedGraph *oriented, const int8_t *sides, const int *ordered_edges,
                            Rotation *rotation) {
    const OrientedEdge *edges = oriented->edges;
    size_t node_count = (size_t)oriented->node_count;
    int *scratch = (int *)allocate(3 * node_count, sizeof(int));
    if (!scratch) return -1;
    int *next_positions = scratch, *left_terminals = scratch + node_count, *right_terminals = scratch + 2 * node_count;
    memcpy(next_positions, oriented->out_offsets, node_count * sizeof(int));

    for (int root = 0; root < (int)node_count; root++) {
        if (oriented->parent_edges[root] >= 0) continue;
        int node = root;
        for (;;) {
            if (next_positions[node] == oriented->out_offsets[node + 1]) {
                int parent_edge = oriented->parent_edges[node];
                if (parent_edge < 0) break;
                node = edges[parent_edge].source;
                continue;
            }
            int edge = ordered_edges[next_positions[node]++];
            int target = edges[edge].target, terminal = edges[edge].terminal;
            if (edges[edge].is_tree_edge) {
                left_terminals[node] = right_terminals[node] = terminal;
                node = target;
            } else if (sides[edge] > 0) {
                insert_after(rotation, right_terminals[target], terminal ^ 1);
            } else {
                insert_before(rotation, left_terminals[target], terminal ^ 1);
                left_terminals[target] = terminal ^ 1;
            }
        }
    }
    free(scratch);
    return 1;
}

/*
 * Add the edges the simple graph left out. The terminals of a self-loop go next to
 * each other, a parallel edge directly next to its representative: after it at one
 * node and before it at the other, so that the two bound a face. Self-loops go first,
 * so that none comes between parallel edges.
 */
static void insert_loops_and_parallel_edges(const EdgeList *edges, const int *representatives, Rotation *rotation) {
    for (int edge = 0; edge < (int)edges->edge_count; edge++) {
        int node = EDGE_FIRST_ENDPOINT(edges, edge);
        if (representatives[edge] < 0 || node != EDGE_SECOND_ENDPOINT(edges, edge)) continue;
        append_terminal(rotation, node, 2 * edge);
        append_terminal(rotation, node, 2 * edge + 1);
    }
    for (int edge = 0; edge < (int)edges->edge_count; edge++) {
        int representative = representatives[edge];
        if (representative < 0 || representative == edge) continue;
        int same_direction = EDGE_FIRST_ENDPOINT(edges, edge) == EDGE_FIRST_ENDPOINT(edges, representative);
        int terminal = 2 * edge + !same_direction;
        insert_after(rotation, 2 * representative, terminal);
        insert_before(rotation, 2 * representative + 1, terminal ^ 1);
    }
}

/* ── The three phases, each returning 1, 0 when the graph is not planar, or -1 with MemoryError set ── */

/* Phase 1 on the simple graph of the representatives; fills oriented, whose arrays the caller frees. */
static int orient_graph(const GraphContext *graph, const int *representatives, OrientedGraph *oriented) {
    size_t node_count = (size_t)oriented->node_count, edge_count = (size_t)oriented->edge_count;
    OrientedEdge *finished_edges = (OrientedEdge *)allocate(edge_count, sizeof(OrientedEdge));
    if (!finished_edges) return -1;
    oriented->node_indices = (int *)allocate(node_count, sizeof(int));
    int status = oriented->node_indices ? orient_edges(graph, representatives, finished_edges, oriented->node_indices) : -1;
    if (status == 1) {
        oriented->edges = (OrientedEdge *)allocate(edge_count, sizeof(OrientedEdge));
        oriented->out_offsets = (int *)allocate(node_count + 1, sizeof(int));
        oriented->parent_edges = (int *)allocate(node_count, sizeof(int));
        status = oriented->edges && oriented->out_offsets && oriented->parent_edges
                     ? sort_by_nesting_depth(finished_edges, oriented) : -1;
    }
    free(finished_edges);
    return status;
}

/* Phase 2: the side of every oriented edge into sides, 1 right and -1 left. */
static int choose_sides(const OrientedGraph *oriented, int8_t *sides) {
    size_t edge_count = (size_t)oriented->edge_count;
    LeftRightPartition partition = {oriented->edges, (int *)allocate(edge_count, sizeof(int)), sides,
                                    (ConflictPair *)allocate(edge_count, sizeof(ConflictPair)), 0};
    int status = -1;
    if (partition.references && partition.pairs) {
        memset(partition.references, -1, edge_count * sizeof(int));
        memset(sides, 1, edge_count);
        status = partition_left_right(oriented, &partition);
        if (status == 1) resolve_sides(&partition, oriented->edge_count);
    }
    free(partition.references);
    free(partition.pairs);
    return status;
}

/* Phase 3: the rotation of the simple graph. */
static int embed_simple_graph(const OrientedGraph *oriented, const int8_t *sides, Rotation *rotation) {
    int *ordered_edges = (int *)allocate((size_t)oriented->edge_count, sizeof(int));
    if (!ordered_edges) return -1;
    order_outgoing_edges(oriented, sides, ordered_edges, rotation);
    int status = place_back_edges(oriented, sides, ordered_edges, rotation);
    free(ordered_edges);
    return status;
}

int planar_embedding(const GraphContext *graph, const uint8_t *two_terminal_edges, const uint8_t *node_mask,
                     int32_t *start_terminals, int32_t *next_terminals) {
    const EdgeList *edges = &graph->node_ids.edges;
    size_t node_count = (size_t)graph->node_ids.node_count, edge_count = (size_t)edges->edge_count;
    memset(start_terminals, -1, node_count * sizeof(int32_t));
    if (edge_count == 0) return 1;

    OrientedGraph oriented = {graph->node_ids.node_count, 0, NULL, NULL, NULL, NULL};
    Rotation rotation = {start_terminals, next_terminals, NULL};
    int8_t *sides = NULL;
    int *representatives = (int *)allocate(edge_count, sizeof(int));
    int status = representatives ? choose_representatives(graph, two_terminal_edges, node_mask, representatives,
                                                          &oriented.edge_count) : -1;
    if (status == 1) status = orient_graph(graph, representatives, &oriented);
    if (status == 1) {
        sides = (int8_t *)allocate((size_t)oriented.edge_count, 1);
        status = sides ? choose_sides(&oriented, sides) : -1;
    }
    if (status == 1) {
        rotation.previous_terminals = (int32_t *)allocate(2 * edge_count, sizeof(int32_t));
        memset(next_terminals, -1, 2 * edge_count * sizeof(int32_t));
        status = rotation.previous_terminals ? embed_simple_graph(&oriented, sides, &rotation) : -1;
    }
    if (status == 1) insert_loops_and_parallel_edges(edges, representatives, &rotation);
    free(representatives);
    free(sides);
    free(oriented.edges);
    free(oriented.out_offsets);
    free(oriented.parent_edges);
    free(oriented.node_indices);
    free(rotation.previous_terminals);
    return status;
}
