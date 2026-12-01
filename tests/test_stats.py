"""Tests for the timings reported by ``Problem.stats`` and ``compile(...).stats``."""

import dataclasses
import gc
from time import perf_counter

import numpy as np

import sparsediffpy as sp

EVALUATIONS = ("objective", "gradient", "constraints", "jacobian", "hessian")


def _problem():
    x = sp.Variable(3, 1)
    prob = sp.Problem(sp.sum(sp.exp(x)), [sp.sum(x ** 2), x[0] * x[1]])
    x.value = [1.0, 2.0, 3.0]
    return x, prob


def test_calls_follow_the_cache():
    x, prob = _problem()
    assert all(getattr(prob.stats, name).calls == 0 for name in EVALUATIONS)
    prob.hessian(1.0, [1.0, 1.0])  # needs every other stage once
    assert all(getattr(prob.stats, name).calls == 1 for name in EVALUATIONS)
    prob.hessian(2.0, [1.0, 1.0])  # same point: only the Hessian runs again
    prob.jacobian()
    stats = prob.stats
    assert stats.hessian.calls == 2
    assert all(getattr(stats, name).calls == 1 for name in EVALUATIONS[:-1])
    x.value = [2.0, 2.0, 3.0]
    prob.objective()
    assert prob.stats.objective.calls == 2
    assert prob.stats.gradient.calls == 1


def test_times_are_split_into_python_and_engine():
    _, prob = _problem()
    prob.hessian(1.0, [1.0, 1.0])
    stats = prob.stats
    rows = [getattr(stats, f.name) for f in dataclasses.fields(stats)
            if f.name != "_compiled"]
    assert len(rows) == 7
    for row in rows:
        assert row.python >= 0 and row.engine >= 0
        assert row.total == row.python + row.engine
    assert stats.python == sum(row.python for row in rows)
    assert stats.engine == sum(row.engine for row in rows)
    assert stats.engine > 0 and stats.python > 0


def test_build_time_counts_each_operator_once():
    x = sp.Variable(50, 1)
    start = perf_counter()
    f = sp.sum(x[0] ** 2)
    for i in range(1, 50):
        f = f + (x[i] - 1.0) ** 2 / 2.0  # operators that call other operators
    wall = perf_counter() - start
    stats = sp.Problem(f).stats
    assert 0 < stats.build.python <= wall
    assert stats.build.engine == 0 and stats.build.calls == 0


def test_no_timed_function_calls_another(monkeypatch):
    # With a clock that ticks once per reading, a timed call that calls no other
    # timed one is charged exactly 1; one that nests is charged more.
    from sparsediffpy import _expression
    ticks = iter(range(10 ** 6))
    monkeypatch.setattr(_expression, "perf_counter", lambda: next(ticks))
    x, y, X = sp.Variable(3, 1), sp.Variable(3, 1), sp.Variable(3, 3)
    z = sp.Variable(1, 1)
    A, Q = np.ones((3, 3)), np.eye(3)
    made = [
        x + 1.0, 1.0 + x, x - y, 1.0 - x, -x, x * y, 2.0 * x, x / 2.0, A @ x,
        x.T @ A, x ** 2, x[0], x[1:3], X[0, :], X.T, sp.power(x, 3),
        sp.broadcast(z, (3, 1)), sp.index_flat(x, [0, 2], (2, 1)), sp.exp(x),
        sp.log(x), sp.atan2(x, y), sp.sum(X, axis=0), sp.prod(x),
        sp.reshape(X, 9, 1), sp.trace(X), sp.diag_vec(x), sp.hstack([x, y]),
        sp.vstack([x, y]), sp.quad_form(x, Q), sp.quad_over_lin(x, z),
        sp.rel_entr(x, y),
    ]
    assert [e._build_time for e in made] == [1] * len(made)


def test_build_time_only_counts_the_problems_own_expressions():
    x = sp.Variable(2000, 1)
    small = sp.sum(x[0] ** 2)
    big = small
    for i in range(1, 2000):
        big = big + x[i] ** 2
    assert sp.Problem(small).stats.build.python < sp.Problem(big).stats.build.python


def test_setup_time():
    x = sp.Variable(200, 1)
    f = sp.sum(sp.exp(x) * x)
    start = perf_counter()
    prob = sp.Problem(f)
    wall = perf_counter() - start
    setup = prob.stats.setup
    assert setup.engine > 0
    assert setup.total <= wall


def test_stats_is_a_snapshot():
    _, prob = _problem()
    prob.objective()
    before = prob.stats
    calls, python = before.hessian.calls, before.python
    prob.hessian(1.0, [1.0, 1.0])
    assert (before.hessian.calls, before.python) == (calls, python)
    assert prob.stats.hessian.calls == calls + 1


def test_table():
    _, prob = _problem()
    prob.gradient()
    lines = str(prob.stats).splitlines()
    header = lines[0].split()
    assert header[::3] == ["calls", "engine"] and header[1] == "python"
    assert header[2] == header[4] in ("(s)", "(ms)", "(us)")  # scaled to the total
    names = [line.split()[0] for line in lines[1:-1]]
    # phases that never ran are left out
    assert names == ["build", "setup", "objective", "gradient", "total"]
    assert lines[3].split()[1] == "1"  # objective was called once
    shares = [int(s.rstrip("%")) for s in lines[-1].split()]
    assert sum(shares) == 100


def test_compiled_expression_stats():
    x = sp.Variable(3, 1)
    fn = sp.compile(sp.exp(x))
    x.value = [1.0, 2.0, 3.0]
    fn.forward()
    fn.hessian(np.ones(3))
    stats = fn.stats
    assert (stats.constraints.calls, stats.jacobian.calls, stats.hessian.calls) \
        == (1, 1, 1)
    names = [line.split()[0] for line in str(stats).splitlines()[1:-1]]
    assert names == ["build", "setup", "forward", "jacobian", "hessian", "total"]


def test_verbose_prints_setup_from_python(capfd):
    x = sp.Variable(3, 1)
    prob = sp.Problem(sp.sum(sp.exp(x)), verbose=True)
    printed = capfd.readouterr().out.splitlines()
    assert [line.split()[0] for line in printed[1:]] == ["build", "setup"]
    del prob
    gc.collect()
    assert capfd.readouterr().out == ""  # the engine's own banner stays off

    sp.Problem(sp.sum(sp.exp(x)))
    assert capfd.readouterr().out == ""
