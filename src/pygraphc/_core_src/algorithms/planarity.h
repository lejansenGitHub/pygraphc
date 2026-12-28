/* Planarity test and planar embedding of an undirected graph of two-terminal edges. */
#ifndef PYGRAPHC_CORE_PLANARITY_H
#define PYGRAPHC_CORE_PLANARITY_H

#include "../models.h"

/*
 * Whether the graph can be drawn in the plane without crossings and, if so, in
 * which cyclic order the terminals lie around each node. Edge e has terminals 2e
 * and 2e + 1 at its first and second endpoint. next_terminals (2 * edge_count
 * entries) names the terminal after each one, in the same sense of rotation at
 * every node, and start_terminals (node_count entries) one terminal at each node.
 * Both hold -1 for a node without an edge and for an edge that is masked or at a
 * masked node. two_terminal_edges is the edge mask with the terminal mask folded in.
 *
 * The left-right planarity test after U. Brandes, "The Left-Right Planarity Test"
 * (2009), whose algorithms 1 to 6 the functions of planarity.c name. Linear in
 * nodes and edges, without recursion. Returns 1 when planar, 0 when not (the
 * arrays are then unspecified), or -1 with MemoryError set.
 */
PYGRAPHC_INTERNAL int planar_embedding(const GraphContext *graph, const uint8_t *two_terminal_edges,
                                       const uint8_t *node_mask, int32_t *start_terminals, int32_t *next_terminals);

#endif
