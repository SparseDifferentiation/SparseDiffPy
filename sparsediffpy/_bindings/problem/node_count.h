#ifndef PROBLEM_NODE_COUNT_H
#define PROBLEM_NODE_COUNT_H

#include "common.h"
#include "vectorize.h"
#include "vectorize/utils.h" /* n_child_slots, child_slot */
#include <stdint.h>

/* Private helpers that let Python see what the engine's vectorization pass did
   to a problem: the size of the expression graph before and after, and the
   number of constraints the problem ends up with. */

/* Counts the distinct nodes reachable from the roots. The walk keeps its own
   stack, so a deep graph (a long sum built in a loop) cannot overflow the C
   stack, and a set of the nodes seen, so a shared node is counted once.
   Returns -1 if out of memory. */
static Py_ssize_t count_reachable_nodes(expr **roots, Py_ssize_t n_roots)
{
    size_t cap = 1024, len = 0; /* the set: open addressing, cap a power of 2 */
    size_t stack_cap = 1024, top = 0;
    expr **set = (expr **) calloc(cap, sizeof(expr *));
    expr **stack = (expr **) malloc(stack_cap * sizeof(expr *));
    Py_ssize_t result = -1;
    if (!set || !stack) goto done;

    for (Py_ssize_t r = 0; r < n_roots; r++)
    {
        stack[top++] = roots[r];
        while (top > 0)
        {
            expr *node = stack[--top];

            /* insert node in the set, or skip it if it is there already */
            size_t h = (size_t) (((uintptr_t) node >> 4) * 0x9E3779B97F4A7C15ull);
            size_t slot = h & (cap - 1);
            while (set[slot] && set[slot] != node)
            {
                slot = (slot + 1) & (cap - 1);
            }
            if (set[slot]) continue;
            set[slot] = node;
            len++;

            if (2 * len > cap) /* keep the set at most half full */
            {
                size_t new_cap = 2 * cap;
                expr **new_set = (expr **) calloc(new_cap, sizeof(expr *));
                if (!new_set) goto done;
                for (size_t i = 0; i < cap; i++)
                {
                    if (!set[i]) continue;
                    size_t g = (size_t) (((uintptr_t) set[i] >> 4) *
                                         0x9E3779B97F4A7C15ull);
                    size_t s = g & (new_cap - 1);
                    while (new_set[s])
                    {
                        s = (s + 1) & (new_cap - 1);
                    }
                    new_set[s] = set[i];
                }
                free(set);
                set = new_set;
                cap = new_cap;
            }

            int n_slots = n_child_slots(node);
            if (top + (size_t) n_slots > stack_cap)
            {
                while (top + (size_t) n_slots > stack_cap)
                {
                    stack_cap *= 2;
                }
                expr **new_stack =
                    (expr **) realloc(stack, stack_cap * sizeof(expr *));
                if (!new_stack) goto done;
                stack = new_stack;
            }
            for (int i = 0; i < n_slots; i++)
            {
                expr *child = *child_slot(node, i);
                if (child) stack[top++] = child;
            }
        }
    }
    result = (Py_ssize_t) len;

done:
    free(set);
    free(stack);
    return result;
}

/* count_nodes(list of expression capsules) -> number of distinct nodes */
static PyObject *py_count_nodes(PyObject *self, PyObject *args)
{
    PyObject *list;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &list))
    {
        return NULL;
    }

    Py_ssize_t n = PyList_Size(list);
    expr **roots = (expr **) malloc((n > 0 ? n : 1) * sizeof(expr *));
    if (!roots)
    {
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++)
    {
        roots[i] = (expr *) PyCapsule_GetPointer(PyList_GetItem(list, i),
                                                 EXPR_CAPSULE_NAME);
        if (!roots[i])
        {
            free(roots);
            PyErr_SetString(PyExc_ValueError, "invalid expression capsule");
            return NULL;
        }
    }

    Py_ssize_t count = count_reachable_nodes(roots, n);
    free(roots);
    if (count < 0)
    {
        return PyErr_NoMemory();
    }
    return PyLong_FromSsize_t(count);
}

/* problem_count_nodes(problem) -> number of distinct nodes under the problem's
   objective and constraints, as they are after new_problem */
static PyObject *py_problem_count_nodes(PyObject *self, PyObject *args)
{
    PyObject *prob_capsule;
    if (!PyArg_ParseTuple(args, "O", &prob_capsule))
    {
        return NULL;
    }
    problem *prob =
        (problem *) PyCapsule_GetPointer(prob_capsule, PROBLEM_CAPSULE_NAME);
    if (!prob)
    {
        PyErr_SetString(PyExc_ValueError, "invalid problem capsule");
        return NULL;
    }

    Py_ssize_t n = (Py_ssize_t) prob->n_constraints + 1;
    expr **roots = (expr **) malloc(n * sizeof(expr *));
    if (!roots)
    {
        return PyErr_NoMemory();
    }
    roots[0] = prob->objective;
    for (int i = 0; i < prob->n_constraints; i++)
    {
        roots[i + 1] = prob->constraints[i];
    }

    Py_ssize_t count = count_reachable_nodes(roots, n);
    free(roots);
    if (count < 0)
    {
        return PyErr_NoMemory();
    }
    return PyLong_FromSsize_t(count);
}

/* problem_n_constraints(problem) -> number of constraint expressions the
   problem holds, which the vectorization pass can make smaller than the number
   passed to make_problem */
static PyObject *py_problem_n_constraints(PyObject *self, PyObject *args)
{
    PyObject *prob_capsule;
    if (!PyArg_ParseTuple(args, "O", &prob_capsule))
    {
        return NULL;
    }
    problem *prob =
        (problem *) PyCapsule_GetPointer(prob_capsule, PROBLEM_CAPSULE_NAME);
    if (!prob)
    {
        PyErr_SetString(PyExc_ValueError, "invalid problem capsule");
        return NULL;
    }
    return PyLong_FromLong(prob->n_constraints);
}

#endif /* PROBLEM_NODE_COUNT_H */
