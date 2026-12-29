/* Minimum-cost flow on a directed graph with node supplies. */
#ifndef PYGRAPHC_CORE_MIN_COST_FLOW_H
#define PYGRAPHC_CORE_MIN_COST_FLOW_H

#include "../models.h"

/*
 * A directed graph of two-terminal edges with a capacity and a cost per edge and a
 * supply per node (positive: a source, negative: a sink). Entries of masked nodes, of
 * masked edges and of edges at a masked node are never read; a NULL mask masks nothing.
 */
typedef struct {
    int node_count;
    const EdgeList *edges;
    const uint8_t *edge_mask;
    const uint8_t *node_mask;
    const int64_t *capacities;
    const int64_t *costs;
    const int64_t *supplies;
} FlowProblem;

/*
 * The integral flow of least total cost with 0 <= flow <= capacity on every edge
 * and outflow minus inflow equal to the supply at every node. Writes the flow of
 * every edge into flows (0 on an edge that is not part of the problem) and its cost
 * into *total_cost. A self-loop is filled when its cost is negative, else empty.
 *
 * Returns 0, 1 when no feasible flow exists (flows is then meaningless), or -1 with
 * an exception set: ValueError on a negative capacity or supplies that do not sum to
 * 0, OverflowError when the numbers are too large for 64-bit arithmetic, MemoryError.
 */
PYGRAPHC_INTERNAL int min_cost_flow(const FlowProblem *problem, int64_t *flows, int64_t *total_cost);

#endif
