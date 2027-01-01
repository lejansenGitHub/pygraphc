/* Parsing helpers: Python objects and buffers into the data models. */
#ifndef PYGRAPHC_CORE_PARSE_H
#define PYGRAPHC_CORE_PARSE_H

#include "../models.h"

/* ── Buffer-format helpers ── */

static inline int is_int32_format(const char *format, Py_ssize_t itemsize) {
    if (itemsize != 4 || !format) return 0;
    while (*format == '<' || *format == '>' || *format == '=' || *format == '!') format++;
    return *format == 'i';
}

static inline int is_int64_format(const char *format, Py_ssize_t itemsize) {
    if (itemsize != 8 || !format) return 0;
    while (*format == '<' || *format == '>' || *format == '=' || *format == '!') format++;
    return *format == 'l' || *format == 'q';
}

PYGRAPHC_INTERNAL int parse_edges(PyObject *edges_obj, EdgeList *edges);
/* Node ids and edges of pairs of node ids, through the terminal parser; any other edge raises. Returns 0, or -1 with an exception set. */
PYGRAPHC_INTERNAL int node_id_parse(PyObject *node_ids_obj, PyObject *edges_obj, NodeIdContext *context);
/*
 * Node ids and edges of pairs of node ids into a graph on the stack, with its
 * adjacency list when it has edges. Returns 0, or -1 with an exception set and
 * nothing to release; release_graph_by_node_id frees the rest.
 */
PYGRAPHC_INTERNAL int parse_graph_by_node_id(PyObject *node_ids_obj, PyObject *edges_obj, int directed, GraphContext *graph);
PYGRAPHC_INTERNAL void release_graph_by_node_id(GraphContext *graph);
/* The node ids of a graph and their index map, with no edges yet. Returns 0, or -1 with an exception set. */
PYGRAPHC_INTERNAL int node_id_parse_nodes(PyObject *node_ids_obj, NodeIdContext *context);
/*
 * Edges given as an int32 or int64 buffer of shape (edge_count, 2): 1 when
 * parsed, 0 when edges_obj is no such buffer, -1 with an exception set.
 */
PYGRAPHC_INTERNAL int parse_edge_pair_buffer(IntMap *node_index_by_node_id, PyObject *edges_obj, EdgeList *edges);
PYGRAPHC_INTERNAL int node_id_parse_split(PyObject *node_ids_obj, PyObject *first_endpoints_obj, PyObject *second_endpoints_obj,
                                      NodeIdContext *context);
PYGRAPHC_INTERNAL int parse_mask(PyObject *mask_obj, Py_ssize_t expected_length,
                                 const uint8_t **mask_out, Py_buffer *mask_buffer);
/* The node index of a search's source: -1 with ValueError set when the graph has no such node. */
PYGRAPHC_INTERNAL int parse_source(NodeIdContext *node_ids, PyObject *source_obj);
/* 0, or -1 with ValueError set when the node mask (NULL: none) excludes the source. */
PYGRAPHC_INTERNAL int refuse_excluded_source(const uint8_t *node_mask, int source);
/* What parse_counted_weights checks while it reads the weights. */
typedef enum {
    WEIGHTS_ANY,            /* every value */
    WEIGHTS_AT_LEAST_ZERO,  /* a path search over two-terminal edges: no value below 0, no NaN */
    WEIGHTS_TERMINAL,       /* a path search over terminals: no NaN; fills has_sign_bit for parse_pass_weights */
} WeightRule;
/*
 * A float per counted thing (edge or terminal, named in the error messages): a float64 buffer, borrowed, or a
 * sequence, converted. Returns 0, or -1 with ValueError naming the first value the rule refuses.
 */
PYGRAPHC_INTERNAL int parse_counted_weights(PyObject *weights_obj, WeightList *weights, Py_ssize_t expected_count,
                                            const char *counted, WeightRule rule);
PYGRAPHC_INTERNAL int parse_labels(PyObject *labels_obj, int node_count, const int32_t **labels_out, Py_buffer *labels_buffer);

#endif
