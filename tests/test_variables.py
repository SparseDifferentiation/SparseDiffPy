"""Standalone variables: stacking order, shared variables, values and caching."""

import threading

import numpy as np
import pytest
from conftest import check_derivatives, count_calls

import sparsediffpy as sp


def test_both_dimensions_are_required():
    for leaf in (sp.Variable, sp.Parameter):
        with pytest.raises(TypeError):
            leaf(3)
        assert leaf(3, 1).shape == (3, 1) and leaf(1, 3).shape == (1, 3)
    p = sp.Parameter(3, 1, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(p.value, [[1.0], [2.0], [3.0]])
    assert not hasattr(sp, "Scope")


def test_stacking_is_creation_order_not_expression_order():
    x, y = sp.Variable(2, 1), sp.Variable(3, 1)
    fn = sp.compile(sp.vstack([y, x]))  # y comes first in the expression
    assert fn.variables == [x, y]
    x.value, y.value = [1.0, 2.0], [3.0, 4.0, 5.0]
    np.testing.assert_array_equal(fn.get_values(), [1, 2, 3, 4, 5])
    J = np.zeros((5, 5))
    J[:3, 2:], J[3:, :2] = np.eye(3), np.eye(2)  # columns: x, then y
    np.testing.assert_array_equal(fn.jacobian().toarray(), J)

    # the objective only uses y and the constraint only uses x
    prob = sp.Problem(sp.sum(y ** 2), [sp.exp(x)])
    assert prob.variables == [x, y] and prob.n_vars == 5
    np.testing.assert_allclose(prob.gradient(), [0, 0, 6, 8, 10])
    np.testing.assert_allclose(prob.jacobian().toarray(),
                               np.c_[np.diag(np.exp([1.0, 2.0])), np.zeros((2, 3))])


def test_rewriting_an_expression_keeps_the_columns():
    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    x.value, y.value = [1.0, 2.0], [3.0, 4.0]
    f, g = sp.compile(x * y + sp.sin(y)), sp.compile(sp.sin(y) + y * x)
    assert f.variables == g.variables == [x, y]
    np.testing.assert_array_equal(f.jacobian().toarray(), g.jacobian().toarray())
    np.testing.assert_array_equal(f.hessian([1.0, 2.0]).toarray(),
                                  g.hessian([1.0, 2.0]).toarray())


def test_unused_variables_are_skipped():
    x, unused, z = sp.Variable(2, 1), sp.Variable(4, 1), sp.Variable(1, 1)
    fn = sp.compile(z * sp.exp(x))
    assert fn.variables == [x, z] and fn.n_vars == 3
    fn.set_values([0.0, 1.0, 2.0])
    assert unused.value is None
    np.testing.assert_allclose(fn.jacobian().toarray(),
                               np.c_[np.diag(2 * np.exp([0.0, 1.0])), np.exp([0.0, 1.0])])
    assert fn.hessian([1.0, 1.0]).shape == (3, 3)


def test_variables_is_a_copy():
    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    prob = sp.Problem(sp.sum(x * y))
    prob.variables.clear()
    assert prob.variables == [x, y]
    fn = sp.compile(x * y)
    fn.variables.reverse()
    assert fn.variables == [x, y]


def test_variable_shared_by_two_problems():
    x, y, z = sp.Variable(2, 1), sp.Variable(2, 1), sp.Variable(2, 1)
    p1 = sp.Problem(sp.sum(x * y))             # y is at offset 2
    p2 = sp.Problem(sp.sum(sp.exp(y) * z))     # y is at offset 0
    assert p1.variables == [x, y] and p2.variables == [y, z]
    x.value, y.value, z.value = [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]
    np.testing.assert_allclose(p1.gradient(), [3, 4, 1, 2])
    np.testing.assert_allclose(p2.gradient(), np.r_[np.exp([3, 4]) * [5, 6],
                                                    np.exp([3, 4])])

    y.value = [0.0, 1.0]  # moves the point of both problems
    np.testing.assert_allclose(p1.gradient(), [0, 1, 1, 2])
    np.testing.assert_allclose(p2.gradient(), np.r_[np.exp([0, 1]) * [5, 6],
                                                    np.exp([0, 1])])

    p1.set_values([7.0, 8.0, -1.0, 0.5])  # x and y; z keeps its value
    np.testing.assert_array_equal(p2.get_values(), [-1.0, 0.5, 5.0, 6.0])
    np.testing.assert_allclose(p2.objective(), np.exp([-1.0, 0.5]) @ [5.0, 6.0])


def test_unset_variable_raises():
    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    assert x.value is None
    fn = sp.compile(x * y)
    prob = sp.Problem(sp.sum(x * y))
    x.value = [1.0, 2.0]
    for call in (fn.forward, fn.jacobian, lambda: fn.hessian([1.0, 1.0]),
                 fn.get_values, prob.objective, prob.gradient, prob.constraints,
                 prob.jacobian, lambda: prob.hessian(1.0, []), prob.get_values):
        with pytest.raises(ValueError, match=r"Variable with shape \(2, 1\) has no value"):
            call()
    y.value = [3.0, 4.0]
    np.testing.assert_array_equal(fn.forward(), [[3.0], [8.0]])
    assert prob.objective() == 11.0


def test_set_values_round_trips_through_value():
    X, y, z = sp.Variable(2, 2), sp.Variable(3, 1), sp.Variable(1, 2)
    prob = sp.Problem(sp.sum(X) + sp.sum(y) + sp.sum(z))
    assert X.value is None
    u = np.arange(1.0, 10.0)
    prob.set_values(u)  # also works while the variables have no value
    np.testing.assert_array_equal(X.value, [[1, 3], [2, 4]])  # column-major
    np.testing.assert_array_equal(y.value, [[5], [6], [7]])
    np.testing.assert_array_equal(z.value, [[8, 9]])
    np.testing.assert_array_equal(prob.get_values(), u)

    u[:] = 0.0  # the values were copied
    assert prob.get_values()[0] == 1.0
    out = prob.get_values()
    out[:] = -1.0  # and so is what get_values returns
    assert prob.get_values()[0] == 1.0

    y.value = [0.5, 0.25, 0.125]
    np.testing.assert_array_equal(prob.get_values(), [1, 2, 3, 4, .5, .25, .125, 8, 9])
    fn = sp.compile(sp.exp(y))
    fn.set_values([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(prob.get_values()[4:7], [1, 2, 3])


def test_caches_are_kept_at_an_unchanged_point(monkeypatch):
    names = ["problem_objective_forward", "problem_constraint_forward",
             "problem_gradient", "problem_jacobian_eval"]
    calls = {n: count_calls(monkeypatch, n) for n in names}
    counts = lambda: tuple(len(calls[n]) for n in names)  # noqa: E731

    def evaluate(prob):
        prob.objective(), prob.gradient(), prob.constraints(), prob.jacobian()

    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    prob = sp.Problem(sp.sum(x * y), [sp.exp(x) + y])
    prob.set_values([1.0, 2.0, 3.0, 4.0])
    evaluate(prob)
    assert counts() == (1, 1, 1, 1)
    J = prob.jacobian()

    prob.set_values(np.array([1.0, 2.0, 3.0, 4.0]))  # the same point again
    x.value = [1.0, 2.0]
    y.value = np.array([[3.0], [4.0]])
    evaluate(prob)
    assert counts() == (1, 1, 1, 1) and prob.jacobian() is J

    prob.set_values([1.0, 2.0, 3.0, 5.0])  # one entry moved
    evaluate(prob)
    assert counts() == (2, 2, 2, 2) and prob.jacobian() is J


def test_other_problems_keep_their_caches(monkeypatch):
    n_obj = count_calls(monkeypatch, "problem_objective_forward")
    x, y, z = sp.Variable(2, 1), sp.Variable(2, 1), sp.Variable(2, 1)
    p1, p2 = sp.Problem(sp.sum(x * y)), sp.Problem(sp.sum(y * z))
    x.value, y.value, z.value = [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]
    p1.objective(), p2.objective()
    assert len(n_obj) == 2
    p1.set_values([0.0, 0.0, 3.0, 4.0])  # moves x, which p2 does not use
    assert p2.objective() == 39.0 and len(n_obj) == 2
    assert p1.objective() == 0.0 and len(n_obj) == 3
    p1.set_values([0.0, 0.0, 1.0, 1.0])  # moves y, which both use
    assert p2.objective() == 11.0 and len(n_obj) == 4


def test_equal_parameter_assignment_keeps_caches(monkeypatch):
    n_obj = count_calls(monkeypatch, "problem_objective_forward")
    n_upd = count_calls(monkeypatch, "problem_update_params")
    x, a = sp.Variable(2, 1), sp.Parameter(2, 1, value=[1.0, 2.0])
    prob = sp.Problem(sp.sum(a * x))
    x.value = [3.0, 4.0]
    assert prob.objective() == 11.0
    a.value = np.array([[1.0], [2.0]])  # the value it already has
    assert prob.objective() == 11.0
    assert (len(n_obj), len(n_upd)) == (1, 1)
    a.value = [2.0, 2.0]
    assert prob.objective() == 14.0
    assert (len(n_obj), len(n_upd)) == (2, 2)


def test_symmetry_is_checked_on_equal_assignment():
    """A value set before quad_form is checked even when assigned again."""
    x, P = sp.Variable(2, 1), sp.Parameter(2, 2)
    S = np.array([[2.0, 1.0], [1.0, 3.0]])
    P.value = S
    sp.quad_form(x, P)
    P.value = S
    with pytest.raises(ValueError, match="symmetric"):
        P.value = S + np.triu(np.ones((2, 2)), 1)
    np.testing.assert_array_equal(P.value, S)


def test_variable_ids_are_unique_across_threads():
    n_threads, per_thread = 8, 500
    created = [[] for _ in range(n_threads)]
    start = threading.Barrier(n_threads)

    def create(out):
        start.wait()
        for i in range(per_thread):
            out.append(sp.Variable(1, 1) if i % 2 else sp.Parameter(1, 1))

    threads = [threading.Thread(target=create, args=(out,)) for out in created]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = [leaf._id for out in created for leaf in out]
    assert len(set(ids)) == n_threads * per_thread
    for out in created:  # within a thread, later means larger
        assert [leaf._id for leaf in out] == sorted(leaf._id for leaf in out)


def test_compile_example(rng):
    """The compile example of the README, against finite differences."""
    n = 5
    A, x0, w = rng.standard_normal((n, n)), rng.standard_normal(n), rng.standard_normal(n)
    x = sp.Variable(n, 1)
    f = sp.compile(sp.exp(A @ x) + x ** 2)
    x.value = x0
    e = np.exp(A @ x0)
    np.testing.assert_allclose(f.forward(), (e + x0 ** 2)[:, None])
    np.testing.assert_allclose(f.jacobian().toarray(), e[:, None] * A + 2 * np.diag(x0))
    np.testing.assert_allclose(f.hessian(w).toarray(),
                               A.T @ np.diag(w * e) @ A + 2 * np.diag(w))
    check_derivatives(f, x0, w)


def test_problem_example(rng):
    """Two variables in a Problem, against analytic and finite differences."""
    d, N, h = 3, 6, 1e-6
    A = rng.standard_normal((N, d))
    theta0, w0 = rng.standard_normal(d), rng.uniform(0.5, 1.5, N)
    sigma, lam = 0.7, np.array([-1.3])

    theta = sp.Variable(d, 1)
    w = sp.Variable(N, 1)
    prob = sp.Problem(sp.sum(w * sp.logistic(A @ theta)), [sp.sum(w)])
    assert prob.variables == [theta, w]
    theta.value, w.value = theta0, w0

    z = A @ theta0
    s = 1 / (1 + np.exp(-z))  # logistic(z) = log(1 + exp(z)), so this is its slope
    grad = np.r_[A.T @ (w0 * s), np.logaddexp(0, z)]
    H = np.zeros((d + N, d + N))
    H[:d, :d] = A.T @ np.diag(w0 * s * (1 - s)) @ A
    H[:d, d:] = A.T * s
    H[d:, :d] = H[:d, d:].T
    assert prob.objective() == pytest.approx(w0 @ np.logaddexp(0, z))
    np.testing.assert_allclose(prob.gradient(), grad)
    np.testing.assert_allclose(prob.jacobian().toarray(), [np.r_[np.zeros(d), np.ones(N)]])
    np.testing.assert_allclose(prob.hessian(sigma, lam).toarray(), sigma * H, atol=1e-12)

    def lagrangian_gradient(u):
        prob.set_values(u)
        return sigma * prob.gradient() + prob.jacobian().T @ lam

    u0 = np.r_[theta0, w0]
    grad_fd, H_fd = np.zeros(d + N), np.zeros((d + N, d + N))
    for j in range(d + N):
        e = np.zeros(d + N)
        e[j] = h
        prob.set_values(u0 + e)
        f_plus = prob.objective()
        prob.set_values(u0 - e)
        grad_fd[j] = (f_plus - prob.objective()) / (2 * h)
        H_fd[:, j] = (lagrangian_gradient(u0 + e) - lagrangian_gradient(u0 - e)) / (2 * h)
    prob.set_values(u0)
    np.testing.assert_allclose(prob.gradient(), grad_fd, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(prob.hessian(sigma, lam).toarray(), H_fd,
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(theta.value.ravel(), theta0)
