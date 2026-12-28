/* Parsing sequences of 64-bit integers: one value per edge or per node. */
#ifndef PYGRAPHC_CORE_PARSE_INTEGERS_H
#define PYGRAPHC_CORE_PARSE_INTEGERS_H

#include "../models.h"

/* Integers read from Python; zero-initialized it is empty and safe to release. */
typedef struct {
    const int64_t *values;
    int64_t *owned_values;  /* converted from a sequence; NULL when values points into the buffer */
    Py_buffer buffer;       /* held until release, so the caller's array can neither move nor resize */
} Int64List;

/*
 * Read exactly expected_count integers: an int64 buffer (array('q'), a numpy int64
 * array) in place, any other sequence item by item. list_name and counted name the
 * argument and what it has one value for in the error message. Returns 0, or -1
 * with ValueError (wrong length), TypeError (not an integer) or OverflowError set.
 */
PYGRAPHC_INTERNAL int parse_int64_list(PyObject *values_obj, Py_ssize_t expected_count, const char *list_name,
                                       const char *counted, Int64List *list);
PYGRAPHC_INTERNAL void release_int64_list(Int64List *list);

#endif
