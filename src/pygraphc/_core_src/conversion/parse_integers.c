/* Parsing sequences of 64-bit integers: one value per edge or per node. */
#include "parse_integers.h"

static int check_count(Py_ssize_t count, Py_ssize_t expected_count, const char *list_name, const char *counted) {
    if (count == expected_count) return 0;
    PyErr_Format(PyExc_ValueError, "%s length %zd does not match %s count %zd", list_name, count, counted, expected_count);
    return -1;
}

/* Whether the buffer is one dimension of int64 in native byte order. */
static int is_native_int64_buffer(const Py_buffer *buffer) {
    return buffer->ndim == 1 && buffer->itemsize == 8 && buffer->format &&
           (strcmp(buffer->format, "q") == 0 || strcmp(buffer->format, "l") == 0);
}

int parse_int64_list(PyObject *values_obj, Py_ssize_t expected_count, const char *list_name, const char *counted,
                     Int64List *list) {
    memset(list, 0, sizeof *list);
    if (PyObject_GetBuffer(values_obj, &list->buffer, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0) {
        if (is_native_int64_buffer(&list->buffer)) {
            list->values = (const int64_t *)list->buffer.buf;
            return check_count(list->buffer.shape[0], expected_count, list_name, counted);
        }
        PyBuffer_Release(&list->buffer);
    } else {
        PyErr_Clear();
    }
    PyObject *values_fast = PySequence_Fast(values_obj, "capacities, costs and supplies must be sequences of integers");
    if (!values_fast) return -1;
    int status = check_count(PySequence_Fast_GET_SIZE(values_fast), expected_count, list_name, counted);
    if (status == 0) {
        list->owned_values = (int64_t *)malloc((size_t)(expected_count > 0 ? expected_count : 1) * sizeof(int64_t));
        list->values = list->owned_values;
        if (!list->owned_values) { PyErr_NoMemory(); status = -1; }
    }
    PyObject **items = PySequence_Fast_ITEMS(values_fast);
    for (Py_ssize_t index = 0; index < expected_count && status == 0; index++) {
        list->owned_values[index] = PyLong_AsLongLong(items[index]);
        if (list->owned_values[index] == -1 && PyErr_Occurred()) status = -1;
    }
    Py_DECREF(values_fast);
    return status;
}

void release_int64_list(Int64List *list) {
    free(list->owned_values);
    if (list->buffer.obj) PyBuffer_Release(&list->buffer);
}
