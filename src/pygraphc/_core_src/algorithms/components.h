/* Component labelling kernels: union-find components and Tarjan strongly connected components. */
#ifndef PYGRAPHC_CORE_COMPONENTS_H
#define PYGRAPHC_CORE_COMPONENTS_H

#include "../models.h"
#include "terminals.h"

PYGRAPHC_INTERNAL int compute_components_masked(int node_count, EdgeList *edges, const uint8_t *edge_mask,
                                                const uint8_t *node_mask,
                                                ComponentResult *components);
/*
 * Strongly connected components of a parsed directed graph under its edge,
 * terminal and node masks; a multi-terminal edge leads from each active
 * in-terminal to each active out-terminal (D5). Labels cover nodes and, on a
 * graph with multi-terminal edges, edge states (node_count + e) as well.
 * Returns 0, or -1 with an exception set.
 */
PYGRAPHC_INTERNAL int compute_strongly_connected_components(const GraphContext *graph, const uint8_t *edge_mask,
                                                            const TerminalMask *terminal_mask, const uint8_t *node_mask,
                                                            ComponentResult *components);

/*
 * Components of a parsed graph under its edge, terminal and node masks: every edge
 * joins its active terminals. Graphs without multi-terminal edges run the two-terminal
 * instantiation of the same kernel. Returns 0 on success, -1 with an exception set.
 */
PYGRAPHC_INTERNAL int compute_graph_components(GraphContext *graph, const uint8_t *edge_mask,
                                               const TerminalMask *terminal_mask, const uint8_t *node_mask,
                                               ComponentResult *components);

/*
 * The smallest node of each node's component under the masks, -1 for a masked node, into
 * roots (node_count int32s), which serve as their own scratch: a root's slot holds its
 * component's first node from that node on. Returns 0, or -1 with MemoryError set.
 */
PYGRAPHC_INTERNAL int compute_graph_component_roots(GraphContext *graph, const uint8_t *edge_mask,
                                                    const TerminalMask *terminal_mask, const uint8_t *node_mask,
                                                    int32_t *roots);

static inline int compute_components(int node_count, EdgeList *edges, ComponentResult *components) {
    return compute_components_masked(node_count, edges, NULL, NULL, components);
}

#endif
