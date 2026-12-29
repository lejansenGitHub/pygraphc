/*
 * Minimum-cost flow by cost scaling (Goldberg and Tarjan 1990), with the partial
 * augment-relabel search of Kiraly and Kovacs (2012) and the price updates and price
 * refinement of Goldberg (1997).
 *
 * Every edge becomes two residual arcs, one at each end. With a price per node, the
 * reduced cost of an arc is cost + price(tail) - price(head), and a flow is
 * epsilon-optimal when no residual arc has a reduced cost below -epsilon. Costs are
 * scaled by node_count + 1, so an epsilon-optimal flow for epsilon = 1 is optimal: a
 * residual cycle costs at least -node_count and a multiple of node_count + 1.
 *
 * Each phase divides epsilon by SCALING_FACTOR and restores epsilon-optimality. Where
 * adjusting prices and cancelling a few cycles does not suffice (refine_prices), it
 * saturates the violating arcs (open_phase) and moves the excesses this leaves to the
 * deficits along admissible arcs, the residual ones of negative reduced cost, lowering
 * the price of a node that has none (refine). Prices only fall.
 *
 * Known superlinear, n^1.6 to n^1.9: all flow has to travel far, to sinks at many different
 * path costs. A price update opens the way only to the sinks at the nearest of these price
 * levels, so the number of updates grows with the number of levels. Example: a narrow
 * lattice, four long rows with random costs whose left half feeds the right half, takes
 * 28 ms at 4,000 nodes and 2.6 s at 64,000. Raising epsilon in the first phase
 * (first_phase) merges levels, which suffices on paths but not on wider graphs.
 */
#include "min_cost_flow.h"
#include "min_heap.h"

/* The values of Kiraly and Kovacs. */
#define SCALING_FACTOR 16
#define MAX_PATH_LENGTH 4
/* Arc scans refine_prices may spend, and spend between two topological orders, per arc of the network. */
#define REFINEMENT_SCANS 16
#define SCANS_PER_ORDER 2
/* Price updates the first phase spends at the finest epsilon, and later between two raises of epsilon (see first_phase). */
#define FINE_UPDATES 8
#define UPDATES_PER_RAISE 32

/* Scaled costs lie within +-COST_LIMIT and prices within +-PRICE_LIMIT, so no sum of a few of them overflows. Prices only
 * fall, so they start at PRICE_LIMIT. */
#define COST_LIMIT ((int64_t)1 << 58)
#define PRICE_LIMIT ((int64_t)1 << 61)
/* Doubles hold every integer up to here exactly. */
#define DISTANCE_LIMIT ((int64_t)1 << 53)

#define NOT_QUEUED (-1)

typedef enum { FLOW_FAILED = -1, FLOW_SOLVED = 0, FLOW_INFEASIBLE = 1, FLOW_PRICE_OUT_OF_RANGE = 2 } FlowStatus;

typedef struct {
    int64_t cost;      /* scaled; the two arcs of an edge have opposite costs */
    int64_t residual;
    int head;
    int reverse;       /* the other arc of the same edge */
} ResidualArc;

typedef struct {
    int node_count;
    int *first_arc;        /* node_count + 2: the arcs leaving node v are first_arc[v] .. first_arc[v + 1] - 1 */
    ResidualArc *arcs;
    int64_t *excess;       /* inflow minus outflow plus supply */
    int64_t *price;
    int *current_arc;      /* no arc of the node before this one is admissible */
    int *next_in_queue;    /* FIFO queue: the next node, the node itself at the end, NOT_QUEUED outside */
    int first_in_queue;    /* -1 when the queue is empty */
    int last_in_queue;
    int64_t epsilon;
    int64_t relabel_scans_since_update;
    MinHeap heap;          /* of update_prices; between updates its two int arrays are free for others */
    int *node_scratch;
} ResidualNetwork;

static inline int64_t reduced_cost(const ResidualNetwork *network, int tail, const ResidualArc *arc) {
    return arc->cost + network->price[tail] - network->price[arc->head];
}

static void raise_costs_too_large(void) {
    PyErr_SetString(PyExc_OverflowError, "costs are too large for a graph of this size: node prices would exceed 64 bits");
}

/* ── Queue of nodes, each at most once ── */

static inline void enqueue(ResidualNetwork *network, int node) {
    if (network->next_in_queue[node] != NOT_QUEUED) return;
    network->next_in_queue[node] = node;
    if (network->first_in_queue < 0) network->first_in_queue = node;
    else network->next_in_queue[network->last_in_queue] = node;
    network->last_in_queue = node;
}

static inline int dequeue(ResidualNetwork *network) {
    int node = network->first_in_queue, next = network->next_in_queue[node];
    network->first_in_queue = next == node ? -1 : next;
    network->next_in_queue[node] = NOT_QUEUED;
    return node;
}

/* ── Prices ── */

/* How far the reduced cost of an arc lies above what epsilon-optimality demands. */
static inline int64_t slack(const ResidualNetwork *network, int tail, const ResidualArc *arc) {
    return reduced_cost(network, tail, arc) + network->epsilon;
}

static inline int tail_of(const ResidualNetwork *network, int index) {
    return network->arcs[network->arcs[index].reverse].head;
}

/* Send as much as fits around the cycle that closing_arc closes with the arcs entering its nodes. */
static void cancel_cycle(ResidualNetwork *network, int closing_arc, const int *entering_arc) {
    int first_node = network->arcs[closing_arc].head;
    int64_t amount = network->arcs[closing_arc].residual;
    for (int node = tail_of(network, closing_arc); node != first_node; node = tail_of(network, entering_arc[node]))
        if (network->arcs[entering_arc[node]].residual < amount) amount = network->arcs[entering_arc[node]].residual;
    for (int index = closing_arc;; index = entering_arc[tail_of(network, index)]) {
        network->arcs[index].residual -= amount;
        network->arcs[network->arcs[index].reverse].residual += amount;
        if (tail_of(network, index) == first_node) return;
    }
}

/*
 * Order the nodes topologically by the residual arcs without positive slack, by depth-first
 * search. A cycle of such arcs has a negative cost; it is cancelled, and the search goes
 * on from the node that closes it. Returns whether an arc of negative slack is left, or
 * -1 when *scans_left ran out.
 */
static int order_by_slack(ResidualNetwork *network, int *order, int64_t *scans_left) {
    enum { UNSEEN, ON_PATH, FINISHED };
    int *state = network->heap.heap_position, *next_arc = network->current_arc, *entering_arc = network->node_scratch;
    int first_ordered = network->node_count, has_negative_slack = 0;
    for (int node = 0; node < network->node_count; node++) state[node] = UNSEEN;
    for (int root = 0; root < network->node_count; root++) {
        if (state[root] != UNSEEN) continue;
        int node = root;
        state[node] = ON_PATH;
        entering_arc[node] = -1;
        next_arc[node] = network->first_arc[node];
        while (node >= 0) {
            if (next_arc[node] == network->first_arc[node + 1]) {
                state[node] = FINISHED;
                order[--first_ordered] = node;
                node = entering_arc[node] < 0 ? -1 : tail_of(network, entering_arc[node]);
                continue;
            }
            if (--*scans_left < 0) return -1;
            int index = next_arc[node];
            const ResidualArc *arc = &network->arcs[index];
            int64_t arc_slack = arc->residual > 0 ? slack(network, node, arc) : 1;
            if (arc_slack < 0) has_negative_slack = 1;
            if (arc_slack > 0 || state[arc->head] == FINISHED) {
                next_arc[node]++;
            } else if (state[arc->head] == UNSEEN) {
                node = arc->head;
                state[node] = ON_PATH;
                entering_arc[node] = index;
                next_arc[node] = network->first_arc[node];
            } else {
                cancel_cycle(network, index, entering_arc);
                for (; node != arc->head; node = tail_of(network, entering_arc[node])) {
                    state[node] = UNSEEN;
                    --*scans_left;
                }
            }
        }
    }
    return has_negative_slack;
}

/*
 * Try to make the flow epsilon-optimal without a phase of its own: lower the head of
 * every arc of negative slack until none is left, a label-correcting search that starts
 * in topological order and starts over when it has not settled after a few scans. While a
 * negative cycle remains it cannot settle, hence the budget; what it changed
 * until then stays, as a phase can start from any prices. Returns whether it succeeded.
 */
static int refine_prices(ResidualNetwork *network) {
    int *order = network->heap.nodes;
    int64_t arc_count = network->first_arc[network->node_count], scans_left = REFINEMENT_SCANS * arc_count;
    while (scans_left >= 0) {
        int has_negative_slack = order_by_slack(network, order, &scans_left);
        if (has_negative_slack <= 0) return has_negative_slack == 0;
        int64_t scans_before_next_order = scans_left - SCANS_PER_ORDER * arc_count;
        for (int position = 0; position < network->node_count; position++) enqueue(network, order[position]);
        while (network->first_in_queue >= 0 && scans_left >= scans_before_next_order) {
            int node = dequeue(network);
            scans_left -= network->first_arc[node + 1] - network->first_arc[node];
            for (int index = network->first_arc[node]; index < network->first_arc[node + 1]; index++) {
                const ResidualArc *arc = &network->arcs[index];
                if (arc->residual == 0) continue;
                int64_t arc_slack = slack(network, node, arc);
                if (arc_slack >= 0) continue;
                if (network->price[arc->head] + arc_slack < -PRICE_LIMIT) { scans_left = -1; break; }
                network->price[arc->head] += arc_slack;
                enqueue(network, arc->head);
            }
        }
        if (network->first_in_queue < 0 && scans_left >= 0) return 1;
        while (network->first_in_queue >= 0) dequeue(network);
    }
    return 0;
}

/*
 * Lower prices so that every node with excess gets a path of admissible arcs to a
 * deficit: a Dijkstra search backward from all deficits, in which a residual arc is
 * as long as the number of epsilon steps its tail must fall to make it admissible. It
 * stops once every node with excess is reached; the nodes beyond fall as far as the
 * last one reached. An excess that reaches no deficit proves that no feasible flow exists.
 * The queue is rebuilt with the farthest excess first, so that the excesses on a way to
 * the same deficit merge instead of travelling one by one.
 * A node reached over an arc of length 0 is next in order anyway and skips the heap: it
 * waits on a stack linked through current_arc, which is reset at the end.
 */
static FlowStatus update_prices(ResidualNetwork *network) {
    MinHeap *heap = &network->heap;
    int *next_on_stack = network->current_arc, *reached_excesses = network->node_scratch;
    int unreached_excess_count = 0, reached_excess_count = 0, top_of_stack = -1;
    double last_distance = 0.0;
    heap->size = 0;
    network->first_in_queue = -1;
    for (int node = 0; node < network->node_count; node++) {
        heap->distance[node] = HUGE_VAL;
        heap->heap_position[node] = -1;
        network->next_in_queue[node] = NOT_QUEUED;
        if (network->excess[node] > 0) unreached_excess_count++;
        if (network->excess[node] < 0) {
            heap->distance[node] = 0.0;
            heap->heap_position[node] = heap->size;
            heap->nodes[heap->size++] = node;
        }
    }
    while (unreached_excess_count > 0 && (top_of_stack >= 0 || heap->size > 0)) {
        int head = top_of_stack;
        if (head >= 0) top_of_stack = next_on_stack[head];
        else {
            head = min_heap_pop(heap);
            last_distance = heap->distance[head];
        }
        if (network->excess[head] > 0) {
            unreached_excess_count--;
            reached_excesses[reached_excess_count++] = head;
        }
        for (int index = network->first_arc[head]; index < network->first_arc[head + 1]; index++) {
            const ResidualArc *arc = &network->arcs[index];
            int tail = arc->head;
            if (heap->distance[tail] <= last_distance || network->arcs[arc->reverse].residual == 0) continue;
            int64_t cost_from_tail = -reduced_cost(network, head, arc);
            double distance = last_distance;
            if (cost_from_tail >= 0) distance += (double)(cost_from_tail / network->epsilon + 1);
            if (distance >= heap->distance[tail]) continue;
            heap->distance[tail] = distance;
            if (heap->heap_position[tail] < 0) {
                if (distance == last_distance) {
                    next_on_stack[tail] = top_of_stack;
                    top_of_stack = tail;
                    continue;
                }
                heap->heap_position[tail] = heap->size;
                heap->nodes[heap->size++] = tail;
            }
            min_heap_sift_up(heap, heap->heap_position[tail]);
        }
    }
    if (unreached_excess_count > 0) return FLOW_INFEASIBLE;
    if (last_distance > (double)DISTANCE_LIMIT || last_distance > (double)(2 * PRICE_LIMIT / network->epsilon)) return FLOW_PRICE_OUT_OF_RANGE;
    for (int node = 0; node < network->node_count; node++) {
        double steps = heap->distance[node] < last_distance ? heap->distance[node] : last_distance;
        network->price[node] -= (int64_t)steps * network->epsilon;
        if (network->price[node] < -PRICE_LIMIT) return FLOW_PRICE_OUT_OF_RANGE;
        network->current_arc[node] = network->first_arc[node];
    }
    while (reached_excess_count > 0) enqueue(network, reached_excesses[--reached_excess_count]);
    network->relabel_scans_since_update = 0;
    return FLOW_SOLVED;
}

/* Relabels that scanned every arc once pay for the search. Counting relabels instead would let a node of high degree scan
 * its arcs once per node of the graph. */
static inline int needs_price_update(const ResidualNetwork *network) {
    return network->relabel_scans_since_update > network->first_arc[network->node_count];
}

/*
 * Lower the price of a node without admissible arcs as far as epsilon-optimality
 * allows, which makes at least one arc admissible. The reverse of the arc a path
 * entered the node by (-1 at the start of the path) counts as residual, as it will
 * be once the path carries flow. An excess that no arc can take is infeasible.
 */
static FlowStatus relabel(ResidualNetwork *network, int node, int entering_arc) {
    int64_t smallest = INT64_MAX;
    if (entering_arc >= 0) smallest = reduced_cost(network, node, &network->arcs[network->arcs[entering_arc].reverse]);
    for (int index = network->first_arc[node]; index < network->first_arc[node + 1]; index++) {
        const ResidualArc *arc = &network->arcs[index];
        if (arc->residual == 0) continue;
        int64_t cost = reduced_cost(network, node, arc);
        if (cost < smallest) smallest = cost;
    }
    if (smallest == INT64_MAX) return FLOW_INFEASIBLE;
    network->price[node] -= smallest + network->epsilon;
    network->current_arc[node] = network->first_arc[node];
    network->relabel_scans_since_update += network->first_arc[node + 1] - network->first_arc[node];
    return network->price[node] < -PRICE_LIMIT ? FLOW_PRICE_OUT_OF_RANGE : FLOW_SOLVED;
}

/* ── Moving flow ── */

static inline void push(ResidualNetwork *network, int tail, ResidualArc *arc, int64_t amount) {
    arc->residual -= amount;
    network->arcs[arc->reverse].residual += amount;
    network->excess[tail] -= amount;
    network->excess[arc->head] += amount;
}

/* The next admissible arc of a node from its current arc on, or -1. */
static inline int find_admissible_arc(ResidualNetwork *network, int node) {
    for (int index = network->current_arc[node]; index < network->first_arc[node + 1]; index++) {
        const ResidualArc *arc = &network->arcs[index];
        if (arc->residual > 0 && reduced_cost(network, node, arc) < 0) {
            network->current_arc[node] = index;
            return index;
        }
    }
    return -1;
}

/*
 * Move excess from start along an admissible path that ends at a deficit or after
 * MAX_PATH_LENGTH arcs. Where the path gets stuck, the node is relabeled and the path
 * steps back. Every node on it passes on all the excess the next arc can take. The path
 * ends early when a price update is due: among nodes cut off from every deficit it
 * would never end by itself, and the update is what detects them.
 */
static FlowStatus augment_from(ResidualNetwork *network, int start) {
    int path[MAX_PATH_LENGTH], length = 0, tip = start;
    while (length < MAX_PATH_LENGTH && network->excess[tip] >= 0 && !needs_price_update(network)) {
        int index = find_admissible_arc(network, tip);
        if (index >= 0) {
            path[length++] = index;
            tip = network->arcs[index].head;
            continue;
        }
        FlowStatus status = relabel(network, tip, length > 0 ? path[length - 1] : -1);
        if (status != FLOW_SOLVED) return status;
        if (length > 0) tip = tail_of(network, path[--length]);
    }
    int tail = start;
    for (int position = 0; position < length; position++) {
        ResidualArc *arc = &network->arcs[path[position]];
        push(network, tail, arc, network->excess[tail] < arc->residual ? network->excess[tail] : arc->residual);
        if (network->excess[tail] > 0) enqueue(network, tail);
        tail = arc->head;
    }
    if (network->excess[tail] > 0) enqueue(network, tail);
    return FLOW_SOLVED;
}

/* Saturate every arc whose reduced cost lies below a bound. */
static void saturate_arcs_below(ResidualNetwork *network, int64_t bound) {
    for (int node = 0; node < network->node_count; node++) {
        for (int index = network->first_arc[node]; index < network->first_arc[node + 1]; index++) {
            ResidualArc *arc = &network->arcs[index];
            if (arc->residual > 0 && reduced_cost(network, node, arc) < bound) push(network, node, arc, arc->residual);
        }
    }
}

/*
 * Make the flow epsilon-optimal at the price of excesses and deficits. Saturating the
 * arcs that violate epsilon-optimality is enough and leaves few excesses, but flow could
 * then circle for long where admissible arcs form a cycle, so these cycles are cancelled
 * first. If that takes too many scans, or at the start, when no price fits yet, every
 * arc of negative reduced cost is saturated, after which no arc is admissible.
 */
static void open_phase(ResidualNetwork *network, int is_first_phase) {
    if (!is_first_phase) {
        int64_t epsilon = network->epsilon, scans_left = REFINEMENT_SCANS * (int64_t)network->first_arc[network->node_count];
        saturate_arcs_below(network, -epsilon);
        network->epsilon = 1;
        int is_acyclic = order_by_slack(network, network->heap.nodes, &scans_left) >= 0;
        network->epsilon = epsilon;
        if (is_acyclic) return;
    }
    saturate_arcs_below(network, 0);
}

/* One phase at a fixed epsilon: move every excess to a deficit, which makes the flow epsilon-optimal and meet every supply. */
static FlowStatus move_excesses(ResidualNetwork *network, int64_t largest_update_count) {
    FlowStatus status = update_prices(network);
    int64_t update_count = 1;
    while (status == FLOW_SOLVED && network->first_in_queue >= 0) {
        int start = network->first_in_queue;
        if (network->excess[start] <= 0) dequeue(network);
        else if (!needs_price_update(network)) status = augment_from(network, start);
        else if (update_count++ < largest_update_count) status = update_prices(network);
        else break;
    }
    return status;
}

/*
 * The first phase, which chooses epsilon as it goes. To the algorithm, a free path of h
 * arcs costs up to h * epsilon, so with a coarse epsilon a long free way around loses
 * against a costly arc, and later phases reroute that flow cycle by cycle. The phase
 * therefore tries the finest epsilon first, with which the flow it ends with is optimal.
 *
 * It gives up after FINE_UPDATES price updates, because at the finest epsilon every
 * update serves only the sinks at the next lowest path cost. With few different path
 * costs that soon ends: a brick wall with one unit per corner took 3 to 5 updates from
 * 4,000 to a million nodes and 6 at 4 million. With many it would take one update per path
 * cost, which 8 cuts short; the failed attempt then adds at most about half to the time.
 *
 * After that epsilon is coarse, and coarser still while the flow has to travel far:
 * larger steps reach many deficits per update, and later phases make up for the lost precision.
 */
static FlowStatus first_phase(ResidualNetwork *network, int64_t largest_scaled_cost, int tries_finest_epsilon) {
    int64_t slots = (int64_t)network->node_count + 1;
    int64_t coarse_epsilon = (largest_scaled_cost - 1) / SCALING_FACTOR + 1;
    int64_t largest_epsilon = PRICE_LIMIT / 8 / slots;   /* a path through all nodes can still fall by one step per node */
    if (largest_scaled_cost < largest_epsilon / slots) largest_epsilon = largest_scaled_cost * slots;
    open_phase(network, 1);
    network->epsilon = largest_scaled_cost / (DISTANCE_LIMIT / slots) + 1;   /* no path is longer than DISTANCE_LIMIT steps */
    FlowStatus status = FLOW_SOLVED;
    if (tries_finest_epsilon && network->epsilon < coarse_epsilon) {
        status = move_excesses(network, FINE_UPDATES);
        if (status != FLOW_SOLVED || network->first_in_queue < 0) return status;
    }
    if (network->epsilon < coarse_epsilon) network->epsilon = coarse_epsilon;
    while (1) {
        int may_raise = network->epsilon <= largest_epsilon / SCALING_FACTOR;
        status = move_excesses(network, may_raise ? UPDATES_PER_RAISE : INT64_MAX);
        if (status != FLOW_SOLVED || network->first_in_queue < 0) return status;
        network->epsilon *= SCALING_FACTOR;
    }
}

/* ── From the problem to the network and back ── */

static inline int is_problem_edge(const FlowProblem *problem, Py_ssize_t edge) {
    if (problem->edge_mask && problem->edge_mask[edge]) return 0;
    return !problem->node_mask || !(problem->node_mask[EDGE_FIRST_ENDPOINT(problem->edges, edge)] ||
                                    problem->node_mask[EDGE_SECOND_ENDPOINT(problem->edges, edge)]);
}

/* A self-loop moves no flow between nodes, so it is settled outside the network. */
static inline int is_network_edge(const FlowProblem *problem, Py_ssize_t edge) {
    return EDGE_FIRST_ENDPOINT(problem->edges, edge) != EDGE_SECOND_ENDPOINT(problem->edges, edge) && is_problem_edge(problem, edge);
}

static inline uint64_t magnitude(int64_t value) { return value < 0 ? -(uint64_t)value : (uint64_t)value; }

/* Add to a sum of magnitudes that must stay within int64; returns whether it does. */
static inline int add_within_int64(uint64_t *sum, uint64_t summand) {
    if (summand > (uint64_t)INT64_MAX - *sum) return 0;
    *sum += summand;
    return 1;
}

/*
 * Check the problem and find its largest absolute cost. No excess can exceed the
 * sum of all capacities and absolute supplies, so bounding that sum rules out overflow
 * in every push. Returns 0, or -1 with an exception set.
 */
static int check_problem(const FlowProblem *problem, uint64_t *largest_cost) {
    uint64_t volume = 0;
    int64_t balance = 0;
    int fits = problem->edges->edge_count <= INT32_MAX / 2;
    for (int node = 0; node < problem->node_count && fits; node++) {
        if (problem->node_mask && problem->node_mask[node]) continue;
        fits = add_within_int64(&volume, magnitude(problem->supplies[node]));
        if (fits) balance += problem->supplies[node];
    }
    *largest_cost = 0;
    for (Py_ssize_t edge = 0; edge < problem->edges->edge_count && fits; edge++) {
        if (!is_problem_edge(problem, edge)) continue;
        if (problem->capacities[edge] < 0) {
            PyErr_Format(PyExc_ValueError, "capacity of edge %zd is negative", edge);
            return -1;
        }
        fits = add_within_int64(&volume, (uint64_t)problem->capacities[edge]);
        if (magnitude(problem->costs[edge]) > *largest_cost) *largest_cost = magnitude(problem->costs[edge]);
    }
    if (!fits) {
        PyErr_SetString(PyExc_OverflowError, "the sum of all capacities and absolute supplies must stay below 2^63");
        return -1;
    }
    if (balance != 0) {
        PyErr_Format(PyExc_ValueError, "supplies must sum to 0, got %lld", (long long)balance);
        return -1;
    }
    if (*largest_cost > (uint64_t)COST_LIMIT / ((uint64_t)problem->node_count + 1)) { raise_costs_too_large(); return -1; }
    return 0;
}

static void release_network(ResidualNetwork *network) {
    free(network->first_arc); free(network->arcs); free(network->excess); free(network->price);
    free(network->current_arc); free(network->next_in_queue); free(network->node_scratch);
    free(network->heap.distance); free(network->heap.nodes); free(network->heap.heap_position);
}

/* Memory for the network, to be released in any case. Returns 0, or -1 with MemoryError set. */
static int allocate_network(ResidualNetwork *network, int node_count, Py_ssize_t edge_count) {
    size_t slots = (size_t)node_count + 1;
    memset(network, 0, sizeof *network);
    network->node_count = node_count;
    network->first_in_queue = -1;
    network->first_arc = (int *)calloc(slots + 1, sizeof(int));
    network->arcs = (ResidualArc *)malloc((2 * (size_t)edge_count + 1) * sizeof(ResidualArc));
    network->excess = (int64_t *)calloc(slots, sizeof(int64_t));
    network->price = (int64_t *)malloc(slots * sizeof(int64_t));
    network->current_arc = (int *)malloc(slots * sizeof(int));
    network->next_in_queue = (int *)malloc(slots * sizeof(int));
    network->node_scratch = (int *)malloc(slots * sizeof(int));
    network->heap.distance = (double *)malloc(slots * sizeof(double));
    network->heap.nodes = (int *)malloc(slots * sizeof(int));
    network->heap.heap_position = (int *)malloc(slots * sizeof(int));
    if (network->first_arc && network->arcs && network->excess && network->price && network->current_arc &&
        network->next_in_queue && network->node_scratch && network->heap.distance && network->heap.nodes && network->heap.heap_position) return 0;
    PyErr_NoMemory();
    return -1;
}

/*
 * Fill the network with zero flow and equal prices, and write the forward arc of
 * every network edge to arc_by_edge. The arcs of node v are counted two slots ahead, so
 * that filling them moves first_arc[v + 1] from the start of v to its end.
 */
static void build_network(const FlowProblem *problem, ResidualNetwork *network, int64_t *arc_by_edge) {
    const EdgeList *edges = problem->edges;
    int64_t cost_scale = (int64_t)problem->node_count + 1;
    int *next_arc = network->first_arc + 1;
    for (Py_ssize_t edge = 0; edge < edges->edge_count; edge++) {
        if (!is_network_edge(problem, edge)) continue;
        next_arc[EDGE_FIRST_ENDPOINT(edges, edge) + 1]++;
        next_arc[EDGE_SECOND_ENDPOINT(edges, edge) + 1]++;
    }
    for (int node = 0; node < problem->node_count; node++) {
        next_arc[node + 1] += next_arc[node];
        network->next_in_queue[node] = NOT_QUEUED;
        network->price[node] = PRICE_LIMIT;
        if (!problem->node_mask || !problem->node_mask[node]) network->excess[node] = problem->supplies[node];
    }
    for (Py_ssize_t edge = 0; edge < edges->edge_count; edge++) {
        if (!is_network_edge(problem, edge)) continue;
        int tail = EDGE_FIRST_ENDPOINT(edges, edge), head = EDGE_SECOND_ENDPOINT(edges, edge);
        int forward = next_arc[tail]++, backward = next_arc[head]++;
        int64_t cost = problem->costs[edge] * cost_scale;
        network->arcs[forward] = (ResidualArc){cost, problem->capacities[edge], head, backward};
        network->arcs[backward] = (ResidualArc){-cost, 0, tail, forward};
        arc_by_edge[edge] = forward;
    }
}

/* Replace the forward arc of every network edge in flows by its flow, fill in the other edges, and add up the cost. */
static int read_flows(const FlowProblem *problem, const ResidualNetwork *network, int64_t *flows, int64_t *total_cost) {
    __int128 cost = 0;
    for (Py_ssize_t edge = 0; edge < problem->edges->edge_count; edge++) {
        if (is_network_edge(problem, edge)) flows[edge] = network->arcs[network->arcs[flows[edge]].reverse].residual;
        else flows[edge] = is_problem_edge(problem, edge) && problem->costs[edge] < 0 ? problem->capacities[edge] : 0;
        if (flows[edge] > 0) cost += (__int128)flows[edge] * problem->costs[edge];
    }
    if (cost > INT64_MAX || cost < INT64_MIN) {
        PyErr_SetString(PyExc_OverflowError, "the total cost does not fit into 64 bits");
        return -1;
    }
    *total_cost = (int64_t)cost;
    return 0;
}

/* Build the network and run all phases on it; the flow of a solved problem is then read into flows. */
static FlowStatus solve(const FlowProblem *problem, uint64_t largest_cost, int tries_finest_epsilon, int64_t *flows,
                        int64_t *total_cost) {
    ResidualNetwork network;
    FlowStatus status = FLOW_FAILED;
    if (allocate_network(&network, problem->node_count, problem->edges->edge_count) == 0) {
        build_network(problem, &network, flows);
        status = first_phase(&network, (int64_t)largest_cost * ((int64_t)problem->node_count + 1), tries_finest_epsilon);
        while (status == FLOW_SOLVED && network.epsilon > 1) {
            network.epsilon = (network.epsilon - 1) / SCALING_FACTOR + 1;
            if (refine_prices(&network)) continue;
            open_phase(&network, 0);
            status = move_excesses(&network, INT64_MAX);
        }
        if (status == FLOW_SOLVED && read_flows(problem, &network, flows, total_cost) < 0) status = FLOW_FAILED;
    }
    release_network(&network);
    return status;
}

/*
 * Prices fall further when the first phase tries the finest epsilon. Close to the
 * largest costs allowed that alone can take them out of range, so such a problem is
 * solved again without the attempt before it is refused.
 */
int min_cost_flow(const FlowProblem *problem, int64_t *flows, int64_t *total_cost) {
    uint64_t largest_cost;
    if (check_problem(problem, &largest_cost) < 0) return FLOW_FAILED;
    FlowStatus status = solve(problem, largest_cost, 1, flows, total_cost);
    if (status == FLOW_PRICE_OUT_OF_RANGE) status = solve(problem, largest_cost, 0, flows, total_cost);
    if (status != FLOW_PRICE_OUT_OF_RANGE) return status;
    raise_costs_too_large();
    return FLOW_FAILED;
}
