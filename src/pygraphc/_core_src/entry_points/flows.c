/* Flows: minimum-cost flow. */
#include "entry_points.h"
#include "../algorithms/min_cost_flow.h"
#include "../conversion/parse.h"
#include "../conversion/parse_integers.h"
#include "../conversion/parse_terminals.h"

/* min_cost_flow_ctx(capsule, capacities, costs, supplies[, edge_mask, node_mask, terminal_mask])
 *     -> (total_cost, bytes of int64[edge_count]), or None when no feasible flow exists
 *
 * Capacities and costs hold one int64 per edge, supplies one per node index. An int64
 * buffer is read in place; any other sequence is converted item by item first.
 */
PyObject *py_min_cost_flow_ctx(PyObject *self, PyObject *args) {
    PyObject *capsule, *capacities_obj, *costs_obj, *supplies_obj;
    PyObject *edge_mask_obj = Py_None, *node_mask_obj = Py_None, *terminal_mask_obj = Py_None;
    if (!PyArg_ParseTuple(args, "OOOO|OOO", &capsule, &capacities_obj, &costs_obj, &supplies_obj, &edge_mask_obj,
                          &node_mask_obj, &terminal_mask_obj))
        return NULL;
    GraphContext *graph = require_two_terminal_edges(capsule);
    if (!graph) return NULL;
    if (!graph->directed) {
        PyErr_SetString(PyExc_TypeError, "min_cost_flow requires a directed graph");
        return NULL;
    }
    int node_count = graph->node_ids.node_count;
    Py_ssize_t edge_count = graph->node_ids.edges.edge_count;

    PyObject *result = NULL, *flows = NULL;
    Int64List capacities = {0}, costs = {0}, supplies = {0};
    TerminalMask terminal_mask = {0};
    const uint8_t *edge_mask, *node_mask;
    Py_buffer edge_mask_buffer = {0}, node_mask_buffer = {0};
    if (parse_mask(edge_mask_obj, edge_count, &edge_mask, &edge_mask_buffer) < 0) goto done;
    if (parse_mask(node_mask_obj, node_count, &node_mask, &node_mask_buffer) < 0) goto done;
    if (parse_terminal_mask(graph, terminal_mask_obj, edge_mask, &terminal_mask) < 0) goto done;
    if (parse_int64_list(capacities_obj, edge_count, "capacities", "edge", &capacities) < 0) goto done;
    if (parse_int64_list(costs_obj, edge_count, "costs", "edge", &costs) < 0) goto done;
    if (parse_int64_list(supplies_obj, node_count, "supplies", "node", &supplies) < 0) goto done;
    flows = PyBytes_FromStringAndSize(NULL, edge_count * (Py_ssize_t)sizeof(int64_t));
    if (!flows) goto done;

    FlowProblem problem = {node_count, &graph->node_ids.edges, two_terminal_edge_mask(&terminal_mask, edge_mask), node_mask,
                           capacities.values, costs.values, supplies.values};
    int64_t total_cost;
    int status = min_cost_flow(&problem, (int64_t *)PyBytes_AS_STRING(flows), &total_cost);
    if (status == 0) result = Py_BuildValue("(LO)", (long long)total_cost, flows);
    else if (status > 0) result = Py_NewRef(Py_None);
done:
    Py_XDECREF(flows);
    release_int64_list(&supplies); release_int64_list(&costs); release_int64_list(&capacities);
    release_terminal_mask(&terminal_mask); release_mask(&node_mask_buffer); release_mask(&edge_mask_buffer);
    return result;
}
