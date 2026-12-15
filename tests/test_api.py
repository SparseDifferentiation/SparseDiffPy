"""Variables and values, shape rules, validation errors, parameters, and Problem."""

import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import count_calls

import sparsediffpy as sp
from sparsediffpy import _compile


def test_values_are_column_major():
    X, y = sp.Variable(2, 2), sp.Variable(1, 1)
    X.value = np.array([[1.0, 2.0], [3.0, 4.0]])
    y.value = 5.0
    fn = sp.compile(sp.sum(X) + y)
    np.testing.assert_array_equal(fn.get_values(), [1, 3, 2, 4, 5])
    fn.set_values(np.arange(5.0))
    np.testing.assert_array_equal(X.value, [[0, 2], [1, 3]])
    np.testing.assert_array_equal(y.value, [[4]])


def test_wrong_sizes():
    x = sp.Variable(3, 1)
    p = sp.Parameter(2, 1)
    with pytest.raises(sp.DimensionError):
        x.value = [1.0, 2.0]
    with pytest.raises(sp.DimensionError):
        p.value = [1.0, 2.0, 3.0]
    fn = sp.compile(p[0] * x)
    with pytest.raises(sp.DimensionError):
        fn.set_values(np.zeros(4))
    assert p.value is None and x.value is None


def test_value_shapes():
    """Values need the exact shape, not just the right number of elements."""
    X, r, c, y = (sp.Variable(2, 3), sp.Variable(1, 3),
                  sp.Variable(3, 1), sp.Variable(1, 1))
    P = sp.Parameter(2, 3)
    for leaf in (X, P):
        for bad in (np.zeros(6), np.zeros((3, 2)), np.zeros((6, 1)), 1.0):
            with pytest.raises(sp.DimensionError, match="expected shape"):
                leaf.value = bad
        leaf.value = np.arange(6.0).reshape(2, 3)
        np.testing.assert_array_equal(leaf.value, np.arange(6.0).reshape(2, 3))
    with pytest.raises(sp.DimensionError):
        r.value = np.zeros((3, 1))
    with pytest.raises(sp.DimensionError):
        c.value = np.zeros((1, 3))
    r.value, c.value, y.value = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 7.0
    np.testing.assert_array_equal(r.value, [[1, 2, 3]])
    np.testing.assert_array_equal(c.value, [[4], [5], [6]])
    y.value = [8.0]
    assert y.value.shape == (1, 1)

    fn = sp.compile(sp.exp(X))
    n = fn.n_vars
    assert n == 6
    with pytest.raises(sp.DimensionError, match="values"):
        fn.set_values(np.zeros((n, 1)))
    fn.set_values(np.zeros(n))

    with pytest.raises(sp.DimensionError):
        fn.hessian(np.ones(6))
    assert fn.hessian(np.ones((2, 3))).shape == (n, n)
    fn = sp.compile(sp.exp(c))
    assert fn.hessian(np.ones(3)).shape == fn.hessian(np.ones((3, 1))).shape
    with pytest.raises(sp.DimensionError):
        fn.hessian(np.ones((1, 3)))


@pytest.mark.parametrize("shape", [(0, 1), (-1, 2), (2.0, 1)])
def test_invalid_shapes(shape):
    with pytest.raises((ValueError, TypeError)):
        sp.Variable(*shape)


def test_too_many_entries():
    """Sizes are C ints in the engine; larger shapes must fail before reaching C."""
    big = (65536, 65537)  # 2**32 + 65536 entries
    x = sp.Variable(1, 1)
    a, b = sp.Variable(65536, 1), sp.Variable(1, 65537)
    for make in (lambda: sp.Variable(*big), lambda: sp.Parameter(*big),
                 lambda: sp.broadcast(x, big), lambda: a @ b):
        with pytest.raises(ValueError, match="at most"):
            make()
    assert sp.broadcast(x, (2**31 - 1, 1)).size == 2**31 - 1


def test_large_sparse_constant():
    """A sparse constant is limited by its nonzeros, not by rows times columns."""
    m, n = 65536, 65537  # 2**32 + 65536 entries
    rows, cols = np.array([0, 1, m - 1]), np.array([n - 1, 0, 2])
    A = sps.csr_matrix((np.array([1.0, 2.0, 3.0]), (rows, cols)), (m, n))
    x = sp.Variable(n, 1)
    x.value = np.arange(n, dtype=float)
    fn = sp.compile(A @ x)
    np.testing.assert_array_equal(fn.forward().ravel(), A @ np.arange(n))
    assert abs(fn.jacobian() - A).max() == 0
    row = sp.Variable(1, m)
    row.value = np.zeros(m)
    assert abs(sp.compile(row @ A).jacobian() - A.T).max() == 0
    # any other use would need the matrix dense
    with pytest.raises(ValueError, match="at most"):
        sp.compile(sp.sum(A) * x)
    with pytest.raises(ValueError, match="at most"):
        A * sp.Variable(1, 1)


def test_reevaluates_at_new_values():
    x = sp.Variable(2, 1)
    fn = sp.compile(sp.exp(x))
    for v in ([0.0, 1.0], [2.0, -1.0]):
        x.value = v
        np.testing.assert_allclose(fn.forward(), np.exp(v)[:, None])
        np.testing.assert_allclose(fn.jacobian().diagonal(), np.exp(v))
        np.testing.assert_allclose(fn.hessian([1, 1]).diagonal(), np.exp(v))


def test_two_compiles_share_variables():
    """Each compiled expression stacks only the variables it uses."""
    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    f, g = sp.compile(sp.sin(x)), sp.compile(x * y)
    g.set_values([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(f.forward(), np.sin([[1], [2]]))
    np.testing.assert_allclose(g.forward(), [[3], [8]])
    assert f.jacobian().shape == (2, 2) and g.jacobian().shape == (2, 4)
    assert f.n_vars == 2 and g.n_vars == 4


def test_forward_has_expression_shape():
    x, M = sp.Variable(1, 3), sp.Variable(2, 2)
    x.value, M.value = [1.0, 2.0, 3.0], [[4.0, 6.0], [5.0, 7.0]]
    assert sp.compile(2.0 * x).forward().shape == (1, 3)
    out = sp.compile(sp.exp(M)).forward()
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, np.exp([[4.0, 6.0], [5.0, 7.0]]))  # column-major


def test_constants_must_be_2d():
    x = sp.Variable(3, 1)
    for bad in (np.ones(3), [1.0, 2.0, 3.0], np.zeros((2, 2, 2))):
        with pytest.raises(ValueError, match="2-D"):
            x + bad
        with pytest.raises(ValueError, match="2-D"):
            bad * x
    assert (x + np.array([2.0])).shape == (x + 2.0).shape == (3, 1)
    assert (x + np.ones((3, 1))).shape == (3, 1)


def test_variable_created_after_compile():
    x = sp.Variable(2, 1)
    fn = sp.compile(sp.exp(x))
    sp.Variable(3, 1)
    x.value = [0.0, 1.0]
    np.testing.assert_allclose(fn.forward(), np.exp([[0.0], [1.0]]))
    assert fn.jacobian().shape == (2, 2)


def test_affine_hessian_is_zero():
    x = sp.Variable(3, 1)
    fn = sp.compile(sp.sum(-x[0:2]) + 2.0)
    x.value = [1.0, 2.0, 3.0]
    assert not fn.hessian([1.0]).toarray().any()


def test_shapes():
    x, r, X = sp.Variable(3, 1), sp.Variable(1, 2), sp.Variable(3, 2)
    assert (x + r).shape == (3, 2)
    assert (X @ r.T).shape == (3, 1)
    assert x.T.shape == (1, 3)
    assert x[1].shape == (1, 1) and x[-2:].shape == (2, 1)
    assert r[1].shape == (1, 1) and X[:, 1].shape == (3, 1)
    assert sp.sum(X, axis=1).shape == (1, 3)


@pytest.mark.parametrize("make", [
    lambda: sp.Variable(3, 1) + sp.Variable(2, 1),
    lambda: sp.Variable(3, 2) @ sp.Variable(3, 2),
    lambda: sp.trace(sp.Variable(2, 3)),
    lambda: sp.diag_vec(sp.Variable(1, 3)),
    lambda: sp.reshape(sp.Variable(3, 2), 4, 2),
    lambda: sp.hstack([]),
    lambda: sp.vstack([sp.Variable(2, 1), sp.Variable(2, 2)]),
    lambda: sp.quad_form(sp.Variable(3, 1), np.eye(2)),
    lambda: sp.sum(sp.Variable(2, 2), axis=2),
    lambda: sp.rel_entr(sp.Variable(3, 1), sp.Variable(2, 1)),
])
def test_shape_errors(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("make", [
    lambda x: sp.log(x[1:3]),
    lambda x: sp.entr(2.0 * x),
    lambda x: sp.prod(sp.exp(x)),
    lambda x: sp.quad_over_lin(x, x[0]),
    lambda x: sp.rel_entr(x, x),
])
def test_variable_only_atoms(make):
    with pytest.raises(ValueError):
        make(sp.Variable(4, 1))


@pytest.mark.parametrize("key", [4, -5, [0, 4], (0, 3), (3, 0)])
def test_index_out_of_range(key):
    X = sp.Variable(2, 2) if isinstance(key, tuple) else sp.Variable(4, 1)
    with pytest.raises(IndexError):
        X[key]


def test_index_must_be_explicit():
    x, X = sp.Variable(4, 1), sp.Variable(2, 3)
    for key in (1, slice(0, 2), [0, 1]):
        with pytest.raises(IndexError, match="ambiguous"):
            X[key]
    assert X[1, :].shape == (1, 3) and X[:, 1].shape == (2, 1)
    with pytest.raises(IndexError, match="integer"):
        x[[True, False, True, False]]
    for key in (True, False, np.True_, (True, 0), (0, False)):
        with pytest.raises(IndexError, match="Boolean"):
            x[key]
    with pytest.raises(IndexError, match="1-D"):
        x[np.array([[0, 1]])]
    with pytest.raises(IndexError, match="2 indices"):
        X[0, 0, 0]


def test_compile_errors():
    with pytest.raises(ValueError, match="at least one Variable"):
        sp.compile(sp.Parameter(1, 1, value=1.0) * 2.0)
    with pytest.raises(TypeError):
        sp.Variable(1, 1) ** sp.Variable(1, 1)


def test_expressions_are_not_iterable():
    x, X = sp.Variable(3, 1), sp.Variable(2, 2)
    with pytest.raises(TypeError, match="not iterable"):
        list(x)
    with pytest.raises(TypeError, match="not iterable"):
        sp.Problem(sp.sum(X), X)  # constraints must be a list
    assert sp.Problem(sp.sum(X), [X]).total_constraint_size == 4


def test_none_is_rejected():
    x, p = sp.Variable(2, 1), sp.Parameter(2, 1)
    with pytest.raises(TypeError, match="None"):
        x + None
    with pytest.raises(TypeError, match="None"):
        x.value = None
    with pytest.raises(TypeError, match="None"):
        p.value = None


def test_index_flat_wraps_constants():
    x = sp.Variable(2, 1)
    fn = sp.compile(sp.index_flat(np.array([[5.0], [6.0]]), [1], (1, 1)) + x[0])
    x.value = [1.0, 2.0]
    np.testing.assert_array_equal(fn.forward(), [[7.0]])


def test_index_flat_checks_before_casting():
    """Indices are validated as given, not after conversion to int32."""
    x = sp.Variable(3, 1)
    with pytest.raises(IndexError):
        sp.index_flat(x, np.array([2**32 + 1]), (1, 1))  # would wrap to 1
    for bad in ([1.7], [True]):
        with pytest.raises(TypeError):
            sp.index_flat(x, bad, (1, 1))
    idx = np.array([0, 1], dtype=np.int32)
    e = sp.index_flat(x, idx, (2, 1))
    idx[1] = 10**6  # editing the array afterwards must not reach the engine
    x.value = [10.0, 20.0, 30.0]
    np.testing.assert_array_equal(sp.compile(e).forward(), [[10.0], [20.0]])


def test_numpy_scalar_exponent():
    x = sp.Variable(2, 1)
    f1, f2 = sp.compile(x ** np.int64(2)), sp.compile(x ** np.float32(2))
    x.value = [1.5, -2.0]
    np.testing.assert_array_equal(f1.forward(), x.value ** 2)
    np.testing.assert_array_equal(f2.forward(), x.value ** 2)


def test_division_only_by_nonzero_constants():
    x = sp.Variable(2, 1)
    with pytest.raises(TypeError, match="d \\*\\* -1"):
        x / x
    with pytest.raises(TypeError):
        1.0 / x
    with pytest.raises(ZeroDivisionError):
        x / np.array([[1.0], [0.0]])


def test_quad_form_parameter_must_be_symmetric():
    x = sp.Variable(2, 1)
    N, S = np.array([[1.0, 5.0], [0.0, 1.0]]), np.array([[1.0, 2.0], [2.0, 3.0]])
    with pytest.raises(ValueError, match="symmetric"):
        sp.quad_form(x, sp.Parameter(2, 2, value=N))
    P = sp.Parameter(2, 2, value=S)
    fn = sp.compile(sp.quad_form(x, P))
    with pytest.raises(ValueError, match="symmetric"):
        P.value = N
    x.value = [1.0, 1.0]
    P.value = 2 * S
    np.testing.assert_allclose(fn.jacobian().toarray(), [2 * (2 * S) @ [1.0, 1.0]])


def test_parameter_update_without_recompile():
    x = sp.Variable(3, 1)
    A = sp.Parameter(2, 3, value=np.ones((2, 3)))
    c = sp.Parameter(1, 1, value=1.0)
    fn = sp.compile(c * sp.exp(A @ x))
    x.value = [0.1, 0.2, 0.3]
    for Av, cv in [(np.ones((2, 3)), 1.0), (np.arange(6.0).reshape(2, 3), -2.0)]:
        A.value, c.value = Av, cv
        np.testing.assert_allclose(fn.forward(), cv * np.exp(Av @ x.value))
        J = cv * np.exp(Av @ x.value) * Av
        np.testing.assert_allclose(fn.jacobian().toarray(), J)


def test_parameter_value_is_copied():
    """Editing the assigned array in place must not change the parameter."""
    x = sp.Variable(2, 1)
    x.value = [1.0, 2.0]
    arr = np.ones(2)
    p = sp.Parameter(2, 1, value=arr)
    fn = sp.compile(sp.sum(p * x))
    arr[:] = 10.0
    np.testing.assert_array_equal(p.value, [[1.0], [1.0]])
    assert fn.forward().item() == 3.0


def test_unset_parameter_raises():
    x, p = sp.Variable(2, 1), sp.Parameter(2, 1)
    fn = sp.compile(p * x)
    x.value = [0.0, 0.0]
    with pytest.raises(ValueError, match="Parameter .* no value"):
        fn.forward()
    p.value = [1.0, 2.0]
    np.testing.assert_allclose(fn.forward(), [[0], [0]])


def test_forward_runs_once_per_point(monkeypatch):
    n_fwd = count_calls(monkeypatch, "problem_constraint_forward")
    x, p = sp.Variable(2, 1), sp.Parameter(1, 1, value=1.0)
    fn = sp.compile(p * sp.exp(x))
    x.value = [0.0, 1.0]
    for _ in range(3):
        np.testing.assert_allclose(fn.forward(), np.exp([[0.0], [1.0]]))
    assert len(n_fwd) == 1
    x.value = [1.0, 1.0]
    fn.forward()
    fn.set_values([2.0, 2.0])
    fn.forward()
    assert len(n_fwd) == 3
    p.value = 3.0
    np.testing.assert_allclose(fn.forward(), 3.0 * np.exp([[2.0], [2.0]]))
    assert len(n_fwd) == 4


def test_derivatives_reuse_forward_and_jacobian(monkeypatch):
    n_fwd = count_calls(monkeypatch, "problem_constraint_forward")
    n_jac = count_calls(monkeypatch, "problem_jacobian_eval")
    n_hess = count_calls(monkeypatch, "problem_hessian_eval")
    x = sp.Variable(2, 1)
    fn = sp.compile(sp.exp(x))
    x.value = [0.5, -0.5]
    fn.forward()
    J = fn.jacobian()
    assert fn.jacobian() is J
    fn.hessian([1.0, 1.0])
    fn.hessian([2.0, 0.0])
    assert (len(n_fwd), len(n_jac), len(n_hess)) == (1, 1, 2)
    x.value = [0.0, 0.0]
    fn.hessian([1.0, 1.0])
    assert (len(n_fwd), len(n_jac), len(n_hess)) == (2, 2, 3)


def test_problem_runs_each_stage_once_per_point(monkeypatch):
    names = ["problem_objective_forward", "problem_constraint_forward",
             "problem_gradient", "problem_jacobian_eval", "problem_hessian_eval"]
    calls = {n: count_calls(monkeypatch, n) for n in names}
    counts = lambda: tuple(len(calls[n]) for n in names)  # noqa: E731
    x, a = sp.Variable(2, 1), sp.Parameter(1, 1, value=1.0)
    prob = sp.Problem(sp.sum(a * x ** 2), [sp.exp(x)])
    prob.set_values([1.0, 2.0])
    for _ in range(2):
        prob.hessian(1.0, [1.0, 1.0])
        prob.objective(), prob.gradient(), prob.constraints(), prob.jacobian()
    assert counts() == (1, 1, 1, 1, 2)
    prob.set_values(np.array([1.0, 2.0]))  # equal values: same point
    prob.gradient()
    assert counts() == (1, 1, 1, 1, 2)
    x.value = [1.0, 3.0]
    prob.gradient()
    assert counts() == (2, 1, 2, 1, 2)
    a.value = 2.0
    prob.jacobian()
    assert counts() == (2, 2, 2, 2, 2)


def test_problem():
    x = sp.Variable(3, 1)
    shared = sp.sin(x)
    prob = sp.Problem(sp.sum(sp.exp(shared)), [x[0:2] * x[1:3], shared])
    u = np.array([0.3, -0.5, 0.8])
    s, c = np.sin(u), np.cos(u)
    prob.set_values(u)

    assert prob.objective() == pytest.approx(np.exp(s).sum())
    np.testing.assert_allclose(prob.gradient(), np.exp(s) * c)
    np.testing.assert_allclose(prob.constraints(), np.r_[u[:2] * u[1:], s])

    J = prob.jacobian().toarray()
    np.testing.assert_allclose(J[:2], [[u[1], u[0], 0], [0, u[2], u[1]]])
    np.testing.assert_allclose(J[2:], np.diag(c))

    lam = np.array([1.0, 2.0, 0.5, -1.0, 3.0])
    H = prob.hessian(2.0, lam).toarray()
    H_obj = np.diag(np.exp(s) * (c ** 2 - s))
    H_con = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]]) + np.diag(-s * lam[2:])
    np.testing.assert_allclose(H, 2.0 * H_obj + H_con)

    with pytest.raises(ValueError, match="lagrange"):
        prob.hessian(1.0, np.ones(4))
    with pytest.raises(sp.DimensionError, match="lagrange"):
        prob.hessian(1.0, lam[:, None])
    with pytest.raises(ValueError, match="scalar"):
        sp.Problem(x)


def test_problem_without_constraints():
    x = sp.Variable(2, 1)
    prob = sp.Problem(sp.sum(sp.exp(x)))
    x.value = [0.0, 1.0]
    np.testing.assert_allclose(prob.gradient(), np.exp([0.0, 1.0]))
    assert prob.constraints().shape == (0,)
    assert prob.jacobian().shape == (0, 2)
    np.testing.assert_allclose(prob.hessian(1.0, []).diagonal(), np.exp([0.0, 1.0]))


def test_problem_parameters():
    x, a = sp.Variable(2, 1), sp.Parameter(1, 1, value=2.0)
    prob = sp.Problem(sp.sum(a * x ** 2))
    x.value = [1.0, 3.0]
    assert prob.objective() == pytest.approx(20.0)
    a.value = 0.5
    assert prob.objective() == pytest.approx(5.0)
    np.testing.assert_allclose(prob.gradient(), [1.0, 3.0])


@pytest.mark.parametrize("shared", [True, False])
def test_problem_interleaved_points(shared):
    """Moving the point between a forward and its derivative never goes stale."""
    x = sp.Variable(3, 1)
    e = sp.exp(x)
    obj, con = (sp.sum(e), e * x) if shared else (sp.sum(x * x), sp.exp(x) * x)
    grad = (lambda u: np.exp(u)) if shared else (lambda u: 2 * u)  # noqa: E731
    jac = lambda u: np.exp(u) * (1 + u)  # noqa: E731
    u1, u2 = np.zeros(3), np.array([1.0, 2.0, 3.0])
    prob = sp.Problem(obj, [con])
    prob.set_values(u1)
    prob.objective()
    prob.set_values(u2)
    prob.constraints()
    np.testing.assert_allclose(prob.gradient(), grad(u2))
    prob.set_values(u1)
    np.testing.assert_allclose(prob.jacobian().diagonal(), jac(u1))
    np.testing.assert_allclose(prob.gradient(), grad(u1))


def test_results_are_read_only():
    x, p = sp.Variable(2, 1), sp.Parameter(2, 1, value=[1.0, 2.0])
    fn = sp.compile(p * sp.exp(x))
    prob = sp.Problem(sp.sum(sp.exp(x)), [sp.exp(x)])
    x.value = [0.0, 1.0]
    J, H = prob.jacobian(), prob.hessian(1.0, [1.0, 1.0])
    for arr in (x.value, p.value, fn.forward(), fn.jacobian().data,
                prob.constraints(), prob.gradient(),
                J.data, J.indices, J.indptr, H.data, H.indices, H.indptr):
        with pytest.raises(ValueError, match="read-only"):
            arr[0] = 5.0
    np.testing.assert_array_equal(x.value, [[0.0], [1.0]])
    assert prob.get_values().flags.writeable


def test_jacobian_and_hessian_are_reused_in_place():
    """One matrix per problem; its values follow the point and the weights."""
    x = sp.Variable(2, 1)
    prob = sp.Problem(sp.sum(sp.exp(x)), [x ** 2])
    fn = sp.compile(sp.exp(x))
    x.value = [1.0, 2.0]
    J, H, Jf = prob.jacobian(), prob.hessian(1.0, [0.0, 0.0]), fn.jacobian()
    J1, H1 = J.copy(), H.copy()  # a copy keeps the values of this evaluation
    np.testing.assert_allclose(J.toarray(), np.diag([2.0, 4.0]))
    np.testing.assert_allclose(H.toarray(), np.diag(np.exp([1.0, 2.0])))

    assert prob.hessian(0.0, [1.0, 3.0]) is H  # new weights, same matrix
    np.testing.assert_allclose(H.toarray(), np.diag([2.0, 6.0]))

    x.value = [3.0, -1.0]
    assert prob.jacobian() is J and fn.jacobian() is Jf
    np.testing.assert_allclose(J.toarray(), np.diag([6.0, -2.0]))
    np.testing.assert_allclose(Jf.toarray(), np.diag(np.exp([3.0, -1.0])))
    assert prob.hessian(1.0, [0.0, 0.0]) is H
    np.testing.assert_allclose(H.toarray(), np.diag(np.exp([3.0, -1.0])))
    np.testing.assert_allclose(J1.toarray(), np.diag([2.0, 4.0]))
    np.testing.assert_allclose(H1.toarray(), np.diag(np.exp([1.0, 2.0])))


def test_reused_matrices_match_the_copying_bindings(rng):
    x, y = sp.Variable(3, 1), sp.Variable(3, 1)
    A = rng.standard_normal((4, 3))
    prob = sp.Problem(sp.sum(sp.exp(A @ x) * sp.sum(y ** 2)),
                      [x * y, sp.sin(A @ x), x + y])
    for _ in range(4):
        prob.set_values(rng.standard_normal(6))
        lam = rng.standard_normal(prob.total_constraint_size)
        J, H = prob.jacobian(), prob.hessian(0.7, lam)
        for M, ref in ((J, _compile._C.problem_jacobian(prob._capsule)),
                       (H, _compile._C.problem_hessian(prob._capsule, 0.7, lam))):
            data, indices, indptr, shape = ref
            np.testing.assert_array_equal(M.data, data)
            np.testing.assert_array_equal(M.indices, indices)
            np.testing.assert_array_equal(M.indptr, indptr)
            assert M.shape == shape


def test_reused_matrices_outlive_the_problem():
    """The matrices view engine memory, which they must keep alive."""
    import gc

    def build():
        x = sp.Variable(3, 1)
        prob = sp.Problem(sp.sum(sp.exp(x)), [x ** 2])
        x.value = [1.0, 2.0, 3.0]
        return prob.jacobian(), prob.hessian(1.0, [0.0, 0.0, 0.0])

    J, H = build()
    gc.collect()
    np.zeros(1000)  # give freed memory a chance to be reused
    np.testing.assert_allclose(J.toarray(), np.diag([2.0, 4.0, 6.0]))
    np.testing.assert_allclose(H.toarray(), np.diag(np.exp([1.0, 2.0, 3.0])))


def test_jacobian_and_hessian_without_constraints():
    x = sp.Variable(3, 1)
    prob = sp.Problem(sp.sum(x ** 2))
    x.value = [1.0, 2.0, 3.0]
    J = prob.jacobian()
    assert J.shape == (0, 3) and J.nnz == 0
    np.testing.assert_allclose(prob.hessian(1.0, []).toarray(), 2.0 * np.eye(3))
    assert prob.hessian(1.0, []) is prob.hessian(2.0, [])


def test_hessian_without_prior_jacobian():
    """hessian() must refresh the Jacobian values the engine's Hessian reuses."""
    x, y = sp.Variable(2, 1), sp.Variable(2, 1)
    fn = sp.compile(x * y + sp.sin(x * y))
    prob = sp.Problem(sp.sum(x * y), [x * y])
    for u in ([0.1, 0.2, 0.3, 0.4], [1.0, -2.0, 0.5, 3.0]):
        prob.set_values(u)
        xy, xv, yv = np.multiply(u[:2], u[2:]), np.array(u[:2]), np.array(u[2:])
        w = np.array([1.0, 2.0])
        # d2/dx_i dy_i of w_i * (x_i y_i + sin(x_i y_i))
        d2 = lambda a, b: w * (-np.sin(xy) * a * b)  # noqa: E731
        off = np.diag(w * (1 + np.cos(xy)) + d2(xv, yv))
        H = np.block([[np.diag(d2(yv, yv)), off], [off, np.diag(d2(xv, xv))]])
        np.testing.assert_allclose(fn.hessian(w).toarray(), H, atol=1e-12)

        H_prob = np.block([[np.zeros((2, 2)), np.diag(2.0 + w)],
                           [np.diag(2.0 + w), np.zeros((2, 2))]])
        np.testing.assert_allclose(prob.hessian(2.0, w).toarray(), H_prob,
                                   atol=1e-12)


def _entrywise_sum(x, n):
    """sum_i x[i]^2 written the slow way, one entry at a time."""
    e = x[0] ** 2
    for i in range(1, n):
        e = e + x[i] ** 2
    return e


def test_entrywise_warning():
    x = sp.Variable(2000, 1)
    e = _entrywise_sum(x, 2000)
    with pytest.warns(sp.PerformanceWarning, match="2000 individual entries") as rec:
        sp.Problem(e, [e, 2 * e])  # shared nodes are counted once
    assert len(rec) == 1


def test_entrywise_warning_says_what_vectorization_did(monkeypatch):
    monkeypatch.setattr(_compile, "_ENTRYWISE_WARN_THRESHOLD", 30)
    x = sp.Variable(40, 1)
    e = _entrywise_sum(x, 40)
    recurrence = x[0]  # each step needs the one before: nothing to merge
    for i in range(1, 40):
        recurrence = sp.sin(recurrence) + x[i]

    with pytest.warns(sp.PerformanceWarning) as rec:
        prob = sp.Problem(e)
    before, after = prob._n_nodes
    assert prob.vectorized and after < before
    assert (f"Vectorization was applied: the engine rewrote the expression graph "
            f"from {before} to {after} nodes") in str(rec[0].message)
    assert "still slow" in str(rec[0].message)

    with pytest.warns(sp.PerformanceWarning, match="Vectorization was not applied"):
        prob = sp.Problem(recurrence)
    assert not prob.vectorized

    # without the pass the message says nothing about vectorization
    for build in (lambda: sp.Problem(e, vectorize=False),
                  lambda: sp.compile(e, vectorize=False),
                  lambda: sp.CompiledExpression(recurrence, vectorize=False)):
        with pytest.warns(sp.PerformanceWarning, match="Prefer array") as rec:
            build()
        assert len(rec) == 1
        assert "ectoriz" not in str(rec[0].message)


def test_entrywise_warning_not_raised():
    x, y = sp.Variable(2000, 1), sp.Variable(1, 1)
    g = y
    for _ in range(1500):  # scalar recurrence: many scalar nodes, no indexing
        g = sp.sin(g) + 0.5 * y
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.compile(sp.sum(x ** 2))
        sp.compile(_entrywise_sum(x, 300))
        sp.compile(g)
        sp.Problem(sp.sum(x ** 2), [x[0:1500] ** 2, g])


def test_entrywise_warning_points_at_caller():
    x = sp.Variable(1500, 1)
    e = _entrywise_sum(x, 1500)
    for build in (lambda: sp.Problem(e), lambda: sp.compile(e),
                  lambda: sp.CompiledExpression(e)):
        with pytest.warns(sp.PerformanceWarning) as rec:
            build()
        assert len(rec) == 1
        assert rec[0].filename == __file__
        assert rec[0].lineno == build.__code__.co_firstlineno


def test_entrywise_warning_can_be_silenced():
    x = sp.Variable(1500, 1)
    e = _entrywise_sum(x, 1500)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=sp.PerformanceWarning)
        sp.compile(e)


@pytest.mark.filterwarnings("ignore::sparsediffpy.PerformanceWarning")
def test_compile_deep_sum():
    """A loop-built sum is a chain of adds deeper than the recursion limit."""
    x, p = sp.Variable(3, 1), sp.Parameter(1, 1, value=2.0)
    n_adds = 5000
    assert n_adds > sys.getrecursionlimit()  # each add is one level deeper
    f = x[0]
    for i in range(1, n_adds + 1):
        f = f + p * sp.sin(x[i % 3])
    fn = sp.compile(f)
    u = np.array([0.3, -0.7, 1.1])
    x.value = u
    counts = np.bincount(np.arange(1, n_adds + 1) % 3, minlength=3)
    for pv in (2.0, 3.0):
        p.value = pv
        np.testing.assert_allclose(fn.forward(), [[u[0] + pv * counts @ np.sin(u)]])
        np.testing.assert_allclose(fn.jacobian().toarray(),
                                   [np.eye(3)[0] + pv * counts * np.cos(u)])
        np.testing.assert_allclose(fn.hessian(1.0).toarray(),
                                   np.diag(-pv * counts * np.sin(u)), atol=1e-9)


def test_compile_deep_nonlinear_chain():
    """A deep chain of nonlinear atoms that all reuse one shared subexpression.

    The shared node is shallow on purpose: the engine re-evaluates a shared
    subexpression once per use, so reusing a deep one would take exponential time.
    """
    x = sp.Variable(1, 1)
    n_levels, c = 3000, 1e-3
    shared = sp.sin(x)
    g = x
    for _ in range(n_levels):
        g = sp.sin(g) + c * shared

    x0 = 0.7
    v, d1, d2 = x0, 1.0, 0.0  # g, dg/dx, d2g/dx2 by the chain rule
    for _ in range(n_levels):
        d2 = np.cos(v) * d2 - np.sin(v) * d1 ** 2 - c * np.sin(x0)
        d1 = np.cos(v) * d1 + c * np.cos(x0)
        v = np.sin(v) + c * np.sin(x0)

    x.value = x0
    fn = sp.compile(g)
    np.testing.assert_allclose(fn.forward(), [[v]], rtol=1e-12)
    np.testing.assert_allclose(fn.jacobian().toarray(), [[d1]], rtol=1e-10)
    np.testing.assert_allclose(fn.hessian(1.0).toarray(), [[d2]], rtol=1e-8)

    prob = sp.Problem(sp.sum(g), [g])
    assert prob.objective() == pytest.approx(v, rel=1e-12)
    np.testing.assert_allclose(prob.gradient(), [d1], rtol=1e-10)
    np.testing.assert_allclose(prob.constraints(), [v], rtol=1e-12)
    np.testing.assert_allclose(prob.jacobian().toarray(), [[d1]], rtol=1e-10)
    np.testing.assert_allclose(prob.hessian(1.0, [2.0]).toarray(), [[3 * d2]],
                               rtol=1e-8)
