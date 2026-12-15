"""Turn expressions into an engine problem and evaluate it.

``compile(f)`` is a thin wrapper around ``Problem``: f becomes the only
constraint of a problem with a zero objective, so the engine's constraint
Jacobian is J_f and its Lagrangian Hessian (objective weight 0) is the Hessian
of w' f.
"""

import os
import sys
import warnings
from time import perf_counter

import numpy as np
import scipy.sparse as sps

from sparsediffpy import _sparsediffengine as _C
from sparsediffpy._expression import (
    Constant, Parameter, Variable, _check_size, _flatten_shaped, _flatten_vector,
    _Index, cast_to_const,
)
from sparsediffpy._stats import ProblemStats, Timing


class PerformanceWarning(UserWarning):
    """The problem is written in a way that is likely slow to compile/evaluate."""


# Warn when more than this many single entries are indexed out of arrays.
_ENTRYWISE_WARN_THRESHOLD = 500
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _collect_leaves(exprs):
    """Return (variables, parameters, n_entry_picks, build_time) for exprs.

    The Variables and the Parameters are each in creation order.
    n_entry_picks counts the nodes that index one entry out of an array
    (``x[i]`` or ``X[i, j]``), the signature of a model written entry by entry.
    build_time is the seconds it took to build the expressions in exprs.
    """
    leaves, seen, stack = [], set(), list(exprs)
    n_entry_picks, build_time = 0, 0.0
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        build_time += e._build_time
        if isinstance(e, (Variable, Parameter)):
            leaves.append(e)
        elif (isinstance(e, _Index) and e.shape == (1, 1)
              and e.args[0].shape != (1, 1)):
            n_entry_picks += 1
        stack.extend(e.args)
    leaves.sort(key=lambda leaf: leaf._id)
    variables = [e for e in leaves if isinstance(e, Variable)]
    if not variables:
        raise ValueError("Expression must contain at least one Variable")
    parameters = [e for e in leaves if isinstance(e, Parameter)]
    return variables, parameters, n_entry_picks, build_time


def _warn_if_entrywise(n_entry_picks, vectorize, n_nodes):
    """Warn, at the user's call site, if the problem looks written entry by entry.

    vectorize says whether the engine's vectorization pass ran, and n_nodes is
    the size of the engine's expression graph (before, after) the pass. If the
    pass ran, the message says what it did.
    """
    if n_entry_picks <= _ENTRYWISE_WARN_THRESHOLD:
        return
    advice = ("Prefer array operations, e.g. sp.sum(x ** 2) instead of adding "
              "x[i] ** 2 in a loop.")
    if not vectorize:
        outcome = advice
    elif n_nodes[0] != n_nodes[1]:
        outcome = ("Vectorization was applied: the engine rewrote the expression "
                   f"graph from {n_nodes[0]} to {n_nodes[1]} nodes, so "
                   "derivative evaluation is vectorized, but building the "
                   f"problem entry by entry is still slow. {advice}")
    else:
        outcome = ("Vectorization was not applied: the engine found no entries "
                   f"to merge. {advice}")
    # Attribute the warning to the first frame outside this package, whether
    # the user called Problem, compile or CompiledExpression.
    stacklevel, frame = 1, sys._getframe()
    while frame is not None and os.path.abspath(
            frame.f_code.co_filename).startswith(_PACKAGE_DIR):
        stacklevel, frame = stacklevel + 1, frame.f_back
    warnings.warn(
        f"This problem indexes {n_entry_picks} individual entries out of arrays "
        "(x[i] or X[i, j]), which suggests it was written entry by entry in a "
        "Python loop. Each entry becomes separate nodes in the expression "
        "graph, which slows down compilation and derivative evaluation. "
        f"{outcome} To silence this warning: warnings.filterwarnings(\"ignore\", "
        "category=sp.PerformanceWarning).",
        PerformanceWarning, stacklevel=stacklevel)


def _stack(leaves):
    """Offsets of leaves stacked in order, as {id(leaf): offset}, and the total."""
    offsets, total = {}, 0
    for leaf in leaves:
        offsets[id(leaf)] = total
        total += leaf.size
    return offsets, total


class _Builder:
    """Builds C capsules bottom-up, sharing repeated subexpressions.

    The walk uses an explicit stack rather than recursion, so deep expressions
    (e.g. a long sum built in a Python loop) do not hit Python's recursion
    limit. Nodes are built in the same order as a recursive left-to-right
    post-order traversal.
    """

    def __init__(self, n_vars, offsets):
        self.n_vars = n_vars
        self.offsets = offsets  # {id(leaf): offset}, set by the problem
        self.cache = {}
        self.params = []  # (Parameter, capsule), each once

    def __call__(self, root):
        """Return root's capsule, building any children not built yet."""
        stack = [root]
        while stack:
            e = stack[-1]
            if id(e) in self.cache:
                stack.pop()
                continue
            pending = [a for a in e.args if id(a) not in self.cache]
            if pending:
                stack.extend(reversed(pending))  # build the leftmost child first
                continue
            stack.pop()
            self.cache[id(e)] = self._build_one(e)
        return self.cache[id(root)]

    def _build_one(self, e):
        """Build e's capsule; all of e's children must already be cached."""
        d1, d2 = e.shape
        if isinstance(e, Variable):
            cap = _C.make_variable(d1, d2, self.offsets[id(e)], self.n_vars)
        elif isinstance(e, Parameter):
            values = e._flat if e._flat is not None else np.zeros(e.size)
            cap = _C.make_parameter(d1, d2, self.offsets[id(e)], self.n_vars, values)
            self.params.append((e, cap))
        elif isinstance(e, Constant):
            # Only a constant used as an ordinary operand (e.g. sum(A) or A * x)
            # gets here, and it becomes a dense engine parameter even if its
            # value is sparse. The matrix of a matmul or quad_form does not: it
            # is passed to its node as CSR.
            _check_size(e.shape)
            values = e.dense().ravel(order="F")
            cap = _C.make_parameter(d1, d2, -1, self.n_vars, values)
        else:
            cap = e.make(*[self.cache[id(a)] for a in e.args])
        if _C.get_expr_dimensions(cap) != e.shape:
            raise ValueError(f"Engine shape {_C.get_expr_dimensions(cap)} != "
                             f"expected {e.shape}")
        return cap


def _csr_view(views):
    """csr_matrix sharing the engine's (data, indices, indptr, shape) views."""
    data, indices, indptr, shape = views
    return sps.csr_matrix((data, indices, indptr), shape=shape, copy=False)


def _read_only(arr):
    """Mark arr read-only and return it, so cached results cannot be mutated."""
    arr.flags.writeable = False
    return arr


# The phases the engine times, named as in _C.problem_stats and ProblemStats.
_PHASES = ("setup", "objective", "gradient", "constraints", "jacobian", "hessian")


def _flat_value(leaf, kind):
    """The column-major value of a Variable or Parameter, or raise if unset."""
    if leaf._flat is None:
        raise ValueError(f"{kind} with shape {leaf.shape} has no value; "
                         f"set its value before evaluating")
    return leaf._flat


class Problem:
    """A scalar objective plus a list of constraint expressions.

    Everything is evaluated at the variables' current values: set ``x.value``
    (or ``prob.set_values(u)`` with the flat vector) to move the point, then
    call any method in any order::

        prob.set_values(u)
        prob.objective(); prob.gradient()
        prob.constraints(); prob.jacobian()
        prob.hessian(obj_factor, lagrange)

    The flat vector stacks the variables the problem uses in the order they
    were created, whatever the order they appear in the expressions.
    ``prob.variables`` lists them in that order, which is also the order of
    the columns of the Jacobian and of the Hessian.

    Each engine call runs at most once per point (variable and parameter
    values), and the results are read-only arrays.

    ``jacobian()`` and ``hessian()`` each return the same csr_matrix on every
    call: its sparsity pattern is fixed and its values are refreshed in place,
    so no matrix is built or copied per evaluation. A later evaluation
    overwrites the values, so ``.copy()`` a result you want to keep.

    ``prob.stats`` says where the time went, split into the Python interface
    and the C engine.

    With ``vectorize`` (the default) the engine first merges expressions that
    look alike, such as the terms of ``cos(x[0]) + ... + cos(x[n-1])`` or a
    list of scalar constraints written in a loop, into array operations. This
    changes neither the order of the constraints nor the shape of any result,
    but it changes the order of summation, so values agree with
    ``vectorize=False`` to rounding only. ``prob.vectorized`` says whether the
    engine merged anything.
    """

    def __init__(self, objective, constraints=(), vectorize=True):
        start = perf_counter()
        objective = cast_to_const(objective)
        constraints = [cast_to_const(c) for c in constraints]
        if objective.shape != (1, 1):
            raise ValueError(f"Objective must be scalar, got {objective.shape}")
        self._variables, self._params, n_entry_picks, self._build_time = \
            _collect_leaves([objective, *constraints])
        var_offsets, self.n_vars = _stack(self._variables)
        param_offsets, self._n_params = _stack(self._params)
        self._offsets = [var_offsets[id(v)] for v in self._variables]
        self._param_offsets = [param_offsets[id(p)] for p in self._params]
        offsets = {**var_offsets, **param_offsets}
        # Separate engine nodes for the objective and the constraints, so that
        # neither evaluation can overwrite values the other one reads.
        obj_build = _Builder(self.n_vars, offsets)
        con_build = _Builder(self.n_vars, offsets)
        obj_cap = obj_build(objective)
        con_caps = [con_build(c) for c in constraints]
        # The engine can print its own timings when it frees the problem; the
        # Python layer reports them through stats instead.
        # With vectorize the engine rewires the nodes under the capsules, so
        # each capsule goes into this one problem only (the builders are
        # dropped on return).
        vectorize = bool(vectorize)
        n_before = _C.count_nodes([obj_cap, *con_caps]) if vectorize else None
        self._capsule = _C.make_problem(obj_cap, con_caps, False, vectorize)
        n_after = _C.problem_count_nodes(self._capsule) if vectorize else None
        # Size of the engine's expression graph (before, after) the pass.
        self._n_nodes = (n_before, n_after)
        self.vectorized = vectorize and (
            n_before != n_after
            or _C.problem_n_constraints(self._capsule) != len(con_caps))
        _warn_if_entrywise(n_entry_picks, vectorize, self._n_nodes)
        param_caps = [c for _, c in obj_build.params + con_build.params]
        if param_caps:
            _C.problem_register_params(self._capsule, param_caps)
        _C.problem_init_derivatives(self._capsule)
        self.total_constraint_size = sum(c.size for c in constraints)
        # The engine holds one point: the stacked values in _u, and the
        # parameters. The versions say which values of the variables and
        # parameters it was taken from; results are cached until one changes.
        self._u = np.zeros(self.n_vars)
        self._var_versions = [None] * len(self._variables)
        self._param_versions = [None] * len(self._params)
        self._obj = self._con = self._grad = None
        # The Jacobian and the Hessian are built once, on the engine's own
        # storage; evaluating refreshes their values in place.
        self._jac = _csr_view(_C.problem_jacobian_csr(self._capsule))
        self._hess = _csr_view(_C.problem_hessian_csr(self._capsule))
        self._jac_current = False
        # Wall seconds and number of calls per phase, for stats.
        self._wall = dict.fromkeys(_PHASES, 0.0)
        self._calls = dict.fromkeys(_PHASES, 0)
        self._wall["setup"] = perf_counter() - start

    def _charge(self, phase, start):
        """Charge the time since start to phase, as one call."""
        self._wall[phase] += perf_counter() - start
        self._calls[phase] += 1

    @property
    def stats(self):
        """Timings so far as a ``ProblemStats``; ``print(prob.stats)`` for a table."""
        return self._stats(compiled=False)

    def _stats(self, compiled):
        engine = _C.problem_stats(self._capsule)
        # The engine's time is part of the wall time; the rest is Python.
        rows = {phase: Timing(self._calls[phase],
                              max(self._wall[phase] - engine[phase], 0.0),
                              engine[phase]) for phase in _PHASES}
        if compiled:
            # compile() gives the problem a zero objective, which the engine
            # still evaluates for the Hessian: report it there.
            extra = [rows["objective"], rows["gradient"]]
            h = rows["hessian"]
            rows["hessian"] = Timing(h.calls, h.python + sum(t.python for t in extra),
                                     h.engine + sum(t.engine for t in extra))
            rows["objective"] = rows["gradient"] = Timing()
        return ProblemStats(build=Timing(python=self._build_time), **rows,
                            _compiled=compiled)

    @property
    def variables(self):
        """The problem's variables as a list, in stacking (creation) order."""
        return list(self._variables)

    def set_values(self, array):
        """Set all variables at once from a flat array, stacked as ``variables``.

        Each variable gets its slice, so ``x.value`` reads it back. A variable
        whose slice equals its current value is left alone, so setting the
        same point again keeps the cached results.
        """
        values = _flatten_vector(array, self.n_vars, "values")
        for v, offset in zip(self._variables, self._offsets):
            v._set_flat(values[offset:offset + v.size])

    def get_values(self):
        """The variables' values as a new flat array, stacked as ``variables``."""
        u = np.empty(self.n_vars)
        for v, offset in zip(self._variables, self._offsets):
            u[offset:offset + v.size] = _flat_value(v, "Variable")
        return u

    def _refresh(self):
        """Take the variables' and parameters' values if any changed.

        Costs a comparison per variable and parameter when nothing changed.
        Otherwise the cached results are dropped and the changed values are
        copied to the engine's point.
        """
        var_versions = [v._version for v in self._variables]
        param_versions = [p._version for p in self._params]
        if (var_versions == self._var_versions
                and param_versions == self._param_versions):
            return
        self._obj = self._con = self._grad = None
        self._jac_current = False
        if param_versions != self._param_versions:
            theta = np.empty(self._n_params)
            for p, offset in zip(self._params, self._param_offsets):
                theta[offset:offset + p.size] = _flat_value(p, "Parameter")
            _C.problem_update_params(self._capsule, theta)
            self._param_versions = param_versions
        for i, v in enumerate(self._variables):
            if var_versions[i] != self._var_versions[i]:
                offset = self._offsets[i]
                self._u[offset:offset + v.size] = _flat_value(v, "Variable")
                self._var_versions[i] = var_versions[i]

    def objective(self):
        """Objective value (float)."""
        self._refresh()
        if self._obj is None:
            start = perf_counter()
            self._obj = _C.problem_objective_forward(self._capsule, self._u)
            self._charge("objective", start)
        return self._obj

    def constraints(self):
        """Stacked constraint values, shape (total_constraint_size,)."""
        self._refresh()
        if self._con is None:
            start = perf_counter()
            self._con = _read_only(
                _C.problem_constraint_forward(self._capsule, self._u))
            self._charge("constraints", start)
        return self._con

    def gradient(self):
        """Objective gradient, shape (n_vars,)."""
        self.objective()
        if self._grad is None:
            start = perf_counter()
            self._grad = _read_only(_C.problem_gradient(self._capsule))
            self._charge("gradient", start)
        return self._grad

    def jacobian(self):
        """Constraint Jacobian, csr_matrix of shape (total_constraint_size, n_vars).

        The same matrix is returned on every call, with its values refreshed
        in place; copy it to keep the values of this point.
        """
        self.constraints()
        if not self._jac_current:
            start = perf_counter()
            _C.problem_jacobian_eval(self._capsule)
            self._jac_current = True
            self._charge("jacobian", start)
        return self._jac

    def hessian(self, obj_factor, lagrange):
        """Lagrangian Hessian obj_factor H_f + sum_i lagrange_i H_gi (csr_matrix).

        The same matrix is returned on every call, with its values refreshed
        in place; copy it to keep the values of this call.
        """
        start = perf_counter()
        lagrange = _flatten_vector(lagrange, self.total_constraint_size, "lagrange")
        # The engine's Hessian reads values left by the forwards, the gradient
        # and the Jacobian, so all four must be current (no-ops if they are).
        # They are timed as their own phases, not as part of the Hessian.
        checked = perf_counter()
        self.gradient()
        self.jacobian()
        ready = perf_counter()
        _C.problem_hessian_eval(self._capsule, float(obj_factor), lagrange)
        self._charge("hessian", start + (ready - checked))
        return self._hess


class CompiledExpression:
    """A compiled expression f, evaluated at its variables' current values.

    ``variables`` lists the variables f uses in the order they were created.
    They are stacked in that order: it is the order of the columns of the
    Jacobian and the Hessian and of the flat vector of ``set_values``.
    """

    def __init__(self, expr, vectorize=True):
        self.shape = expr.shape
        self._problem = Problem(Constant(0.0), [expr], vectorize=vectorize)
        self.n_vars = self._problem.n_vars

    @property
    def vectorized(self):
        """Whether the engine's vectorization pass merged anything in f."""
        return self._problem.vectorized

    @property
    def variables(self):
        """The variables f uses as a list, in stacking (creation) order."""
        return self._problem.variables

    def set_values(self, array):
        """Set all variables at once from a flat array, stacked as ``variables``."""
        self._problem.set_values(array)

    def get_values(self):
        """The variables' values as a new flat array, stacked as ``variables``."""
        return self._problem.get_values()

    @property
    def stats(self):
        """Timings so far as a ``ProblemStats``; ``print(fn.stats)`` for a table.

        ``forward()`` is reported in its ``constraints`` field.
        """
        return self._problem._stats(compiled=True)

    def forward(self):
        """f(x) as a read-only array of shape f.shape."""
        return self._problem.constraints().reshape(self.shape, order="F")

    def jacobian(self):
        """Sparse Jacobian df/dx, shape (f.size, n_vars).

        Returned as one reused csr_matrix; see ``Problem.jacobian``.
        """
        return self._problem.jacobian()

    def hessian(self, weights):
        """Sparse Hessian of sum(weights * f(x)), shape (n_vars, n_vars).

        weights has f's shape (a 1-D array is also accepted when f is a vector).
        Returned as one reused csr_matrix; see ``Problem.hessian``.
        """
        return self._problem.hessian(0.0, _flatten_shaped(weights, self.shape))


def compile(expr, vectorize=True):
    """Analyze the sparsity of ``expr`` once and return a CompiledExpression.

    With ``vectorize`` (the default) the engine first merges expressions that
    look alike, e.g. the terms of a sum built in a loop, into array operations;
    see ``Problem``.
    """
    return CompiledExpression(cast_to_const(expr), vectorize)
