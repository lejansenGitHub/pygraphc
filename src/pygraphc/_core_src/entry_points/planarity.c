/* The planar embedding of an undirected graph. */
#include "entry_points.h"
#include "../conversion/parse.h"
#include "../conversion/parse_terminals.h"
#include "../algorithms/planarity.h"

/* planar_embedding_ctx(capsule[, edge_mask, node_mask, terminal_mask])
 *     -> (start_terminals, next_terminals), each bytes of int32, or None when the graph is not planar
 */
PyObject *py_planar_embedding_ctx(PyObject *self, PyObject *args) {
    PyObject *capsule, *edge_mask_obj = Py_None, *node_mask_obj = Py_None, *terminal_mask_obj = Py_None;
    if (!PyArg_ParseTuple(args, "O|OOO", &capsule, &edge_mask_obj, &node_mask_obj, &terminal_mask_obj)) return NULL;
    GraphContext *graph = require_two_terminal_edges(capsule);
    if (!graph) return NULL;
    if (graph->directed) {
        PyErr_SetString(PyExc_TypeError, "planar_embedding is not defined for directed graphs");
        return NULL;
    }
    int node_count = graph->node_ids.node_count;
    Py_ssize_t edge_count = graph->node_ids.edges.edge_count;

    const uint8_t *edge_mask; Py_buffer edge_mask_buffer;
    if (parse_mask(edge_mask_obj, edge_count, &edge_mask, &edge_mask_buffer) < 0) return NULL;
    const uint8_t *node_mask; Py_buffer node_mask_buffer;
    if (parse_mask(node_mask_obj, node_count, &node_mask, &node_mask_buffer) < 0) { release_mask(&edge_mask_buffer); return NULL; }
    TerminalMask terminal_mask;
    if (parse_terminal_mask(graph, terminal_mask_obj, edge_mask, &terminal_mask) < 0) {
        release_mask(&node_mask_buffer); release_mask(&edge_mask_buffer); return NULL;
    }

    PyObject *start_terminals = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)node_count * (Py_ssize_t)sizeof(int32_t));
    PyObject *next_terminals = PyBytes_FromStringAndSize(NULL, 2 * edge_count * (Py_ssize_t)sizeof(int32_t));
    int status = -1;
    if (start_terminals && next_terminals)
        status = planar_embedding(graph, two_terminal_edge_mask(&terminal_mask, edge_mask), node_mask,
                                  (int32_t *)PyBytes_AS_STRING(start_terminals),
                                  (int32_t *)PyBytes_AS_STRING(next_terminals));
    release_terminal_mask(&terminal_mask); release_mask(&node_mask_buffer); release_mask(&edge_mask_buffer);
    if (status == 1) return Py_BuildValue("(NN)", start_terminals, next_terminals);
    Py_XDECREF(start_terminals);
    Py_XDECREF(next_terminals);
    if (status < 0) return NULL;
    Py_RETURN_NONE;
}
