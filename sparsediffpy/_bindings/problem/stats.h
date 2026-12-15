#ifndef PROBLEM_STATS_H
#define PROBLEM_STATS_H

#include "common.h"

/* problem_stats(prob): the engine's accumulated timers in seconds, as a dict
 * keyed by phase. The Python layer subtracts them from its own wall times to
 * get the time spent outside the engine. The dict also has "n_merged", the
 * number of expressions the vectorization pass merged. */
static PyObject *py_problem_stats(PyObject *self, PyObject *capsule)
{
    (void) self;
    problem *prob = (problem *) PyCapsule_GetPointer(capsule, PROBLEM_CAPSULE_NAME);
    if (!prob) return NULL;
    const Diff_engine_stats *s = &prob->stats;
    /* setup: the vectorization pass in new_problem and the sparsity analysis */
    return Py_BuildValue("{s:d,s:d,s:d,s:d,s:d,s:d,s:i}", "setup",
                         s->time_vectorize + s->time_init_derivatives, "objective",
                         s->time_forward_obj,
                         "gradient", s->time_eval_gradient, "constraints",
                         s->time_forward_constraints, "jacobian",
                         s->time_eval_jacobian, "hessian", s->time_eval_hessian,
                         "n_merged", s->n_merged);
}

#endif /* PROBLEM_STATS_H */
