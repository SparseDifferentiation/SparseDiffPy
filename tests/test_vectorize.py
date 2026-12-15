"""The engine's vectorization pass, driven through sp.Problem and sp.compile.

The pass merges expressions that look alike (the terms of a sum built in a
loop, the args of an hstack, a list of constraints) into array operations.
Every test builds its model entry by entry, the way a Python loop does, then
checks that the vectorized problem agrees with the same problem built with
``vectorize=False`` and with finite differences. Where the pass is known to
apply, the test also checks that it did (``Problem.vectorized``, the size of
the engine's graph and the number of constraints the engine holds).
"""

import sys

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import check_derivatives

import sparsediffpy as sp
from sparsediffpy import _sparsediffengine as _C

K = _C.VECTORIZE_MIN_GROUP  # smallest group of like terms the pass merges
N = 2 * K + 3               # a loop length well above the threshold


def chain(terms, start=None):
    """Left-deep chain of binary adds, as ``e = e + term`` in a loop builds."""
    terms = list(terms)
    acc = terms.pop(0) if start is None else start
    for t in terms:
        acc = acc + t
    return acc


def n_engine_constraints(prob):
    return _C.problem_n_constraints(prob._capsule)


def _evaluate(prob, obj_factor, lam):
    return (prob.objective(), prob.gradient(), prob.constraints(),
            prob.jacobian().toarray(), prob.hessian(obj_factor, lam).toarray())


def _check_finite_differences(prob, u, obj_factor, lam, h=1e-6):
    """Gradient, Jacobian and Lagrangian Hessian of prob against central differences."""
    def at(v, f):
        prob.set_values(v)
        return f()

    def lagrangian_gradient():
        return obj_factor * prob.gradient() + prob.jacobian().T @ lam

    _, grad, _, J, H = at(u, lambda: _evaluate(prob, obj_factor, lam))
    grad_fd, J_fd, H_fd = np.zeros_like(grad), np.zeros_like(J), np.zeros_like(H)
    for j in range(u.size):
        e = np.zeros_like(u)
        e[j] = h
        grad_fd[j] = (at(u + e, prob.objective) - at(u - e, prob.objective)) / (2 * h)
        J_fd[:, j] = (at(u + e, prob.constraints) - at(u - e, prob.constraints)) / (2 * h)
        H_fd[:, j] = (at(u + e, lagrangian_gradient)
                      - at(u - e, lagrangian_gradient)) / (2 * h)
    prob.set_values(u)
    tol = dict(rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad, grad_fd, err_msg="gradient", **tol)
    np.testing.assert_allclose(J, J_fd, err_msg="Jacobian", **tol)
    np.testing.assert_allclose(H, H_fd, err_msg="Hessian", **tol)


def check(objective, constraints=(), vectorized=None, n_constraints=None,
          lo=0.5, hi=1.5):
    """Build the problem with and without the pass and compare the two.

    They must agree to rounding at two points drawn from [lo, hi], with
    multipliers that differ per constraint row, and the vectorized one must
    match finite differences. ``vectorized`` and ``n_constraints`` are what the
    pass is expected to do (None: not checked). Returns (on, off).
    """
    constraints = list(constraints)
    on = sp.Problem(objective, constraints)  # the pass is on by default
    off = sp.Problem(objective, constraints, vectorize=False)
    assert off.vectorized is False and off._n_nodes == (None, None)
    assert n_engine_constraints(off) == len(constraints)
    assert on.n_vars == off.n_vars
    assert on.total_constraint_size == off.total_constraint_size
    if vectorized is not None:
        assert on.vectorized is vectorized
        if vectorized:
            assert on._n_nodes[1] != on._n_nodes[0]
        else:
            assert on._n_nodes[1] == on._n_nodes[0]
            assert n_engine_constraints(on) == len(constraints)
    if n_constraints is not None:
        assert n_engine_constraints(on) == n_constraints

    rng = np.random.default_rng(0)
    m = on.total_constraint_size
    for _ in range(2):
        u = rng.uniform(lo, hi, on.n_vars)
        lam, obj_factor = rng.uniform(0.5, 2.0, m), rng.uniform(0.5, 2.0)
        off.set_values(u)
        names = ("objective", "gradient", "constraints", "Jacobian", "Hessian")
        for name, a, b in zip(names, _evaluate(on, obj_factor, lam),
                              _evaluate(off, obj_factor, lam)):
            assert np.shape(a) == np.shape(b), name
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, err_msg=name)
        _check_finite_differences(on, u, obj_factor, lam)
    return on, off


# ---------------------------------------------------------------------------
# Chains of adds: the terms of a sum written in a loop
# ---------------------------------------------------------------------------

def test_sum_of_cos():
    x = sp.Variable(N, 1)
    on, _ = check(chain(sp.cos(x[i]) for i in range(N)), vectorized=True)
    assert on._n_nodes[1] < on._n_nodes[0]  # 3 nodes per entry became a handful
    u = np.linspace(-1.0, 1.0, N)
    on.set_values(u)
    assert on.objective() == pytest.approx(np.cos(u).sum(), rel=1e-12)
    np.testing.assert_allclose(on.gradient(), -np.sin(u), rtol=1e-12)
    np.testing.assert_allclose(on.hessian(1.0, []).toarray(), np.diag(-np.cos(u)),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("start", [0, 0.0, 2.5, np.float64(-1.5)])
def test_chain_started_from_a_number(start):
    """``e = 0`` before the loop puts a constant at the bottom of the chain."""
    x = sp.Variable(N, 1)
    e = start
    for i in range(N):
        e = e + sp.exp(x[i])
    on, _ = check(e, vectorized=True)
    u = np.linspace(0.0, 1.0, N)
    on.set_values(u)
    assert on.objective() == pytest.approx(start + np.exp(u).sum(), rel=1e-12)


def test_builtin_sum_and_augmented_assignment():
    x = sp.Variable(N, 1)
    by_sum = sum(sp.sin(x[i]) for i in range(N))  # starts from the int 0
    by_iadd = sp.sin(x[0])
    for i in range(1, N):
        by_iadd += sp.sin(x[i])
    check(by_sum, [by_iadd], vectorized=True)


def test_chain_built_from_the_right():
    """``e = term + e`` gives a right-deep chain."""
    x = sp.Variable(N, 1)
    e = sp.cos(x[N - 1])
    for i in reversed(range(N - 1)):
        e = sp.cos(x[i]) + e
    check(e, vectorized=True)


def test_balanced_tree_of_adds():
    """Adds grouped pairwise are still one list of terms."""
    x = sp.Variable(16, 1)
    level = [sp.cos(x[i]) for i in range(16)]
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    check(level[0], vectorized=True)


def test_subtracted_and_negated_terms():
    x = sp.Variable(N, 1)
    e = -sp.cos(x[0])
    for i in range(1, N):
        e = e - sp.cos(x[i])
    check(e, vectorized=True)
    alternating = chain((-1) ** i * sp.sin(x[i]) for i in range(N))
    check(alternating, vectorized=True)


def test_least_squares(rng):
    x, b = sp.Variable(N, 1), rng.standard_normal(N)
    on, _ = check(chain((x[i] - b[i]) ** 2 for i in range(N)),
                  vectorized=True)
    u = rng.standard_normal(N)
    on.set_values(u)
    assert on.objective() == pytest.approx(((u - b) ** 2).sum(), rel=1e-12)
    np.testing.assert_allclose(on.gradient(), 2 * (u - b), rtol=1e-12)


def test_weighted_terms(rng):
    x, c = sp.Variable(N, 1), rng.uniform(1.0, 2.0, N)
    check(chain(c[i] * sp.exp(x[i]) for i in range(N)), vectorized=True)
    check(chain(sp.exp(x[i]) * float(c[i]) for i in range(N)),
          vectorized=True)
    check(chain(sp.exp(x[i]) / c[i] for i in range(N)), vectorized=True)


def test_product_of_two_variables():
    x, y = sp.Variable(N, 1), sp.Variable(N, 1)
    on, _ = check(chain(x[i] * y[i] for i in range(N)), vectorized=True)
    u = np.linspace(0.1, 2.0, 2 * N)
    on.set_values(u)
    assert on.objective() == pytest.approx(u[:N] @ u[N:], rel=1e-12)


def test_terms_over_separate_variables():
    """Each term reads the same entry of two arrays and a shifted entry of one."""
    x, y = sp.Variable(N, 1), sp.Variable(N, 1)
    terms = [sp.sin(x[i]) * y[i] + x[(i + 1) % N] ** 2 for i in range(N)]
    check(chain(terms), vectorized=True)


def test_nested_double_loop_over_a_matrix(rng):
    X, C = sp.Variable(4, 5), rng.uniform(0.5, 1.5, (4, 5))
    e = 0.0
    for i in range(4):
        for j in range(5):
            e = e + C[i, j] * X[i, j] ** 2
    on, _ = check(e, vectorized=True)
    U = rng.standard_normal((4, 5))
    X.value = U
    assert on.objective() == pytest.approx((C * U ** 2).sum(), rel=1e-12)
    np.testing.assert_allclose(on.gradient(), (2 * C * U).ravel(order="F"),
                               rtol=1e-12)


def test_row_vector_and_matrix_entries():
    r, X = sp.Variable(1, N), sp.Variable(3, N)
    check(chain(sp.cos(r[0, i]) for i in range(N)), vectorized=True)
    check(chain(sp.exp(X[i % 3, i]) for i in range(N)), vectorized=True)
    check(chain(sp.sin(X[1, i]) * r[0, i] for i in range(N)),
          vectorized=True)


def test_entries_in_any_order_and_repeated(rng):
    x = sp.Variable(N, 1)
    picks = np.r_[rng.permutation(N), rng.integers(0, N, N)]
    on, _ = check(chain(sp.cos(x[int(i)]) for i in picks), vectorized=True)
    u = rng.standard_normal(N)
    on.set_values(u)
    assert on.objective() == pytest.approx(np.cos(u[picks]).sum(), rel=1e-12)
    np.testing.assert_allclose(
        on.gradient(), -np.sin(u) * np.bincount(picks, minlength=N), rtol=1e-12)


def test_negative_indices():
    x = sp.Variable(N, 1)
    check(chain(sp.cos(x[-1 - i]) for i in range(N)), vectorized=True)


def test_vector_valued_terms():
    """sum_i cos(x[3i:3i+3]): the terms are vectors, the result a vector."""
    x = sp.Variable(3 * N, 1)
    f = chain(sp.cos(x[3 * i:3 * i + 3]) for i in range(N))
    assert f.shape == (3, 1)
    fn = sp.compile(f)
    assert fn.vectorized
    u = np.linspace(-1.0, 1.0, 3 * N)
    x.value = u
    np.testing.assert_allclose(fn.forward(), np.cos(u).reshape(N, 3).sum(0)[:, None],
                               rtol=1e-12)
    check_derivatives(fn, u, [1.0, -2.0, 0.5])
    check(sp.sum(f), [f])


def test_scalar_variables():
    """One (1, 1) Variable per term instead of entries of one array."""
    xs = [sp.Variable(1, 1) for _ in range(N)]
    check(chain(sp.cos(v) for v in xs), [chain(v ** 2 for v in xs)])
    check(chain(xs))  # a sum of bare variables


def test_many_small_variables():
    vs = [sp.Variable(2, 1) for _ in range(N)]
    check(chain(v[0] * v[1] for v in vs), [chain(sp.exp(v[1]) for v in vs)])
    check(chain(sp.sum(sp.exp(v)) for v in vs))


def test_few_entries_of_a_large_variable():
    x = sp.Variable(500, 1)
    picks = range(7, 500, 41)
    assert len(picks) >= K
    on, _ = check(chain(sp.cos(x[i]) for i in picks), vectorized=True)
    assert set(np.flatnonzero(on.gradient())) <= set(picks)
    assert on.hessian(1.0, []).nnz == len(picks)


@pytest.mark.parametrize("make", [
    sp.sin, sp.tanh, sp.asinh, sp.atan, sp.xexp, sp.logistic, sp.normal_cdf,
    lambda t: sp.tanh(t) * sp.sinh(t), lambda t: sp.power(t, 1.5),
    lambda t: t ** 3, lambda t: sp.sin(sp.exp(sp.cos(t))),
    lambda t: 3.0 * t + 1.0, lambda t: t / 4.0 - t * t,
], ids=["sin", "tanh", "asinh", "atan", "xexp", "logistic", "normal_cdf",
        "tanh*sinh", "power", "cube", "nested", "affine", "quadratic"])
def test_atoms_in_a_loop(make):
    x = sp.Variable(N, 1)
    check(chain(make(x[i]) for i in range(N)),
          [chain(make(x[i]) for i in range(K))], vectorized=True)


@pytest.mark.parametrize("make", [sp.log, sp.entr, sp.tan, sp.atanh],
                         ids=["log", "entr", "tan", "atanh"])
def test_restricted_domain_atoms_in_a_loop(make):
    """These atoms take a plain Variable, so each term gets a (1, 1) Variable."""
    xs = [sp.Variable(1, 1) for _ in range(N)]
    check(chain(make(v) for v in xs), [make(v) * xs[0] for v in xs],
          vectorized=True, n_constraints=1, lo=0.2, hi=0.8)


def test_bivariate_atoms_in_a_loop():
    xs = [sp.Variable(1, 1) for _ in range(N)]
    ys = [sp.Variable(1, 1) for _ in range(N)]
    pairs = list(zip(xs, ys))
    check(chain(sp.rel_entr(a, b) for a, b in pairs))
    check(chain(sp.quad_over_lin(a, b) for a, b in pairs))
    check(chain(sp.atan2(a, b) for a, b in pairs),
          [a * b for a, b in pairs])


# ---------------------------------------------------------------------------
# The minimum group size, and code that is vectorized already
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, K - 1, K, K + 1, 3 * K])
def test_minimum_group(k):
    """Fewer than VECTORIZE_MIN_GROUP like terms are left exactly as written."""
    x = sp.Variable(3 * K, 1)
    check(chain(sp.cos(x[i]) for i in range(k)), vectorized=k >= K)


@pytest.mark.parametrize("k", [K - 1, K])
def test_minimum_group_of_constraints(k):
    x = sp.Variable(k, 1)
    cons = [sp.exp(x[i]) for i in range(k)]
    on, _ = check(sp.sum(x ** 2), cons, vectorized=k >= K,
                  n_constraints=1 if k >= K else k)
    u = np.linspace(0.0, 1.0, k)
    on.set_values(u)
    np.testing.assert_allclose(on.constraints(), np.exp(u), rtol=1e-12)


def test_hand_vectorized_code_is_left_alone():
    x, y, X = sp.Variable(5, 1), sp.Variable(5, 1), sp.Variable(3, 4)
    A = np.arange(15.0).reshape(3, 5)
    check(sp.sum(x ** 2) + sp.sum(y ** 2), [A @ x, sp.exp(x) * y, X @ x[0:4]],
          vectorized=False)
    check(sp.sum(sp.cos(x)) + sp.sum(sp.exp(X)) + sp.quad_form(y, np.eye(5)),
          vectorized=False)
    fn = sp.compile(sp.sin(x) * y)
    assert fn.vectorized is False


# ---------------------------------------------------------------------------
# Lists the pass can merge only in part, or not at all
# ---------------------------------------------------------------------------

def test_mixed_exponents():
    """x[i] ** p_i: like terms except for the exponent, which is not data."""
    x = sp.Variable(N, 1)
    check(chain(x[i] ** (2 + i % 3) for i in range(N)))
    check(chain(x[i] ** (1.5 + 0.25 * i) for i in range(N)))


def test_terms_that_are_all_different():
    x = sp.Variable(N, 1)
    atoms = [sp.sin, sp.cos, sp.exp, sp.tanh, sp.sinh, sp.logistic, sp.asinh,
             sp.xexp, sp.normal_cdf]
    assert len(atoms) >= K
    check(chain(f(x[i]) for i, f in enumerate(atoms)), vectorized=False)


def test_two_kinds_of_terms_shuffled(rng):
    """cos terms and exp terms in one chain, in no particular order."""
    x = sp.Variable(2 * N, 1)
    terms = [sp.cos(x[i]) for i in range(N)]
    terms += [sp.exp(x[N + i]) * x[i] for i in range(N)]
    order = rng.permutation(2 * N)
    on, _ = check(chain(terms[i] for i in order), vectorized=True)
    u = rng.uniform(0.0, 1.0, 2 * N)
    on.set_values(u)
    assert on.objective() == pytest.approx(
        np.cos(u[:N]).sum() + np.exp(u[N:]) @ u[:N], rel=1e-12)


def test_group_with_leftover_terms():
    """A long run of like terms among a few terms of other kinds."""
    x = sp.Variable(N, 1)
    terms = [sp.tanh(x[0]), x[1] * x[2]]
    terms += [sp.cos(x[i]) for i in range(N)]
    terms += [sp.sum(x ** 2), sp.exp(x[3]), 4.0]
    check(chain(terms), vectorized=True)


def test_group_just_below_and_at_the_threshold_together():
    x = sp.Variable(2 * K, 1)
    terms = [sp.cos(x[i]) for i in range(K)]            # merged
    terms += [sp.exp(x[K + i]) for i in range(K - 1)]   # one short
    check(chain(terms), vectorized=True)


def test_same_structure_different_sources():
    """Like terms that read from different arrays."""
    x, y, z = sp.Variable(N, 1), sp.Variable(N, 1), sp.Variable(N, 1)
    terms = [sp.cos(v[i]) for v in (x, y, z) for i in range(N)]
    check(chain(terms), vectorized=True)
    mixed = [sp.cos((x, y, z)[i % 3][i]) for i in range(N)]
    check(chain(mixed))


def test_terms_of_different_shapes():
    x = sp.Variable(2 * N, 1)
    terms = [sp.sum(sp.cos(x[0:2 + i % 3])) for i in range(N)]
    check(chain(terms))


# ---------------------------------------------------------------------------
# Shared subexpressions
# ---------------------------------------------------------------------------

def test_one_scalar_shared_by_every_term():
    x, y = sp.Variable(N, 1), sp.Variable(1, 1)
    check(chain(sp.exp(y * x[i]) for i in range(N)), vectorized=True)
    check(chain(y * sp.cos(x[i]) + y for i in range(N)), vectorized=True)


def test_loop_invariant_subexpression():
    x = sp.Variable(N, 1)
    invariant = sp.sin(sp.sum(x ** 2))  # one node, used by every term
    check(chain(invariant * x[i] for i in range(N)), [invariant],
          vectorized=True)


def test_subexpression_shared_inside_each_term():
    x = sp.Variable(N, 1)
    terms = []
    for i in range(N):
        t = sp.exp(x[i])
        terms.append(t * t + sp.sin(t))
    check(chain(terms), vectorized=True)


def test_term_used_twice_in_the_chain():
    x = sp.Variable(N, 1)
    terms = [sp.cos(x[i]) for i in range(N)]
    check(chain(terms + terms), vectorized=True)
    check(chain([terms[0]] * N), vectorized=True)  # one node, N times


def test_doubling_dag():
    """e = e + e: a chain whose two operands are the same node."""
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    for _ in range(6):
        e = e + e
    on, _ = check(e)
    u = np.linspace(0.0, 1.0, N)
    on.set_values(u)
    assert on.objective() == pytest.approx(64 * np.cos(u).sum(), rel=1e-12)


def test_chain_shared_by_objective_and_constraints():
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    check(e, [e], vectorized=True)
    check(e, [e, sp.exp(e), e * e], vectorized=True)
    check(sp.exp(e), [sp.sin(e) + x[0]], vectorized=True)


def test_same_expression_as_several_constraints():
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    v = sp.exp(x)
    on, _ = check(sp.sum(x ** 2), [e, e, v, v, e], vectorized=True)
    u = np.linspace(0.0, 1.0, N)
    on.set_values(u)
    s = np.cos(u).sum()
    np.testing.assert_allclose(on.constraints(), np.r_[s, s, np.exp(u), np.exp(u), s],
                               rtol=1e-12)
    cons = [sp.cos(x[i]) for i in range(N)]
    check(sp.sum(x ** 2), cons + cons, vectorized=True)
    check(sp.sum(x ** 2), [cons[0]] * N)


def test_chain_under_another_atom():
    x = sp.Variable(N, 1)
    fn = sp.compile(sp.exp(chain(0.1 * x[i] ** 2 for i in range(N))))
    assert fn.vectorized
    u = np.linspace(-1.0, 1.0, N)
    x.value = u
    np.testing.assert_allclose(fn.forward(), [[np.exp(0.1 * u @ u)]], rtol=1e-12)
    check_derivatives(fn, u, [1.0])


def test_chain_of_chains():
    """Each term of the outer sum is itself a sum written in a loop."""
    X = sp.Variable(N, K)
    rows = [chain(sp.cos(X[i, j]) for j in range(K)) for i in range(N)]
    check(chain(sp.exp(r) for r in rows), vectorized=True)
    check(chain(rows), rows, vectorized=True)


def test_partial_sums():
    """s_k = cos(x[0]) + ... + cos(x[k]): every prefix of one chain is used."""
    x = sp.Variable(N, 1)
    prefixes, e = [], sp.cos(x[0])
    for i in range(1, N):
        e = e + sp.cos(x[i])
        prefixes.append(e)
    on, _ = check(e, prefixes)
    u = np.linspace(0.0, 1.0, N)
    on.set_values(u)
    np.testing.assert_allclose(on.constraints(), np.cumsum(np.cos(u))[1:], rtol=1e-12)


def test_coupled_recurrence():
    """g_{i+1} = sin(g_i) + x[i]: each step needs the one before, nothing to merge."""
    x = sp.Variable(N, 1)
    g, steps = x[0], []
    for i in range(1, N):
        g = sp.sin(g) + x[i]
        steps.append(g)
    check(g, steps, vectorized=False)


def test_deep_terms():
    """Each term is a tall stack of atoms."""
    x = sp.Variable(N, 1)

    def tower(t):
        for _ in range(12):
            t = sp.sin(t) + 0.5 * t
        return t

    check(chain(tower(x[i]) for i in range(N)), vectorized=True)


# ---------------------------------------------------------------------------
# hstack / vstack of entries built in a loop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stack", [sp.hstack, sp.vstack], ids=["hstack", "vstack"])
def test_stack_of_loop_entries(stack):
    x = sp.Variable(N, 1)
    f = stack([sp.cos(x[i]) * x[(i + 1) % N] for i in range(N)])
    fn, ref = sp.compile(f), sp.compile(f, vectorize=False)
    # The engine builds a vstack from transposes, which the pass does not merge.
    assert fn.vectorized is (stack is sp.hstack) and not ref.vectorized
    assert fn.shape == f.shape == ref.shape
    u = np.linspace(-1.0, 1.0, N)
    x.value = u
    expected = (np.cos(u) * np.roll(u, -1)).reshape(f.shape)
    np.testing.assert_allclose(fn.forward(), expected, rtol=1e-12)
    np.testing.assert_allclose(fn.jacobian().toarray(), ref.jacobian().toarray(),
                               rtol=1e-12)
    check_derivatives(fn, u, np.linspace(1.0, 2.0, N))
    check(sp.sum(f), [f], vectorized=stack is sp.hstack)


def test_stack_with_runs_of_different_kinds():
    """Only neighbours merge in an hstack: its args keep their order."""
    x = sp.Variable(N, 1)
    args = [sp.cos(x[i]) for i in range(K)]
    args += [sp.exp(x[0]), x[1] * x[2]]
    args += [sp.cos(x[i]) for i in range(K, N)]   # a second run
    args += [sp.sin(x[i]) for i in range(K - 1)]  # too short to merge
    f = sp.hstack(args)
    on, _ = check(sp.sum(x ** 2), [f], vectorized=True)
    u = np.linspace(0.1, 1.0, N)
    on.set_values(u)
    expected = np.r_[np.cos(u[:K]), np.exp(u[0]), u[1] * u[2], np.cos(u[K:]),
                     np.sin(u[:K - 1])]
    np.testing.assert_allclose(on.constraints(), expected, rtol=1e-12)


def test_stack_of_interleaved_kinds():
    x = sp.Variable(N, 1)
    args = [f(x[i]) for i in range(N) for f in (sp.cos, sp.sin)]
    on, _ = check(sp.sum(x ** 2), [sp.vstack(args)])
    u = np.linspace(0.1, 1.0, N)
    on.set_values(u)
    np.testing.assert_allclose(on.constraints(),
                               np.c_[np.cos(u), np.sin(u)].ravel(), rtol=1e-12)


def test_stack_of_vectors_and_of_chains():
    x, X = sp.Variable(2 * N, 1), sp.Variable(N, K)
    check(sp.sum(x), [sp.hstack([sp.exp(x[2 * i:2 * i + 2]) for i in range(N)])])
    rows = [chain(sp.cos(X[i, j]) for j in range(K)) for i in range(N)]
    check(sp.sum(X ** 2), [sp.vstack(rows)], vectorized=True)


def test_stack_under_a_sum():
    x = sp.Variable(N, 1)
    f = sp.sum(sp.hstack([x[i] ** 2 for i in range(N)]))
    check(f, [sp.exp(sp.vstack([x[i] for i in range(N)]))], vectorized=True)


# ---------------------------------------------------------------------------
# Lists of constraints
# ---------------------------------------------------------------------------

def test_loop_of_scalar_constraints():
    """cos(x_i) - x_{i+1} for each i becomes one vector constraint."""
    n = N
    x = sp.Variable(n, 1)
    obj = sp.sum(sp.exp(x))
    cons = [sp.cos(x[i]) - x[i + 1] for i in range(n - 1)]
    on, off = check(obj, cons, vectorized=True, n_constraints=1)
    hand = sp.Problem(obj, [sp.cos(x[0:n - 1]) - x[1:n]], vectorize=False)

    u = np.linspace(-1.0, 1.0, n)
    hand.set_values(u)
    np.testing.assert_allclose(on.constraints(), np.cos(u[:-1]) - u[1:], rtol=1e-12)
    J, J_hand = on.jacobian(), hand.jacobian()
    assert J.shape == J_hand.shape == (n - 1, n)
    # same rows in the same order, and the same sparsity pattern as by hand
    np.testing.assert_array_equal(J.indptr, J_hand.indptr)
    np.testing.assert_array_equal(J.indices, J_hand.indices)
    np.testing.assert_allclose(J.data, J_hand.data, rtol=1e-12)
    assert J.nnz == off.jacobian().nnz == 2 * (n - 1)


def test_mixed_list_of_constraints_keeps_its_order():
    x = sp.Variable(N, 1)
    cons = [sp.sin(x)]                                            # a vector
    cons += [sp.cos(x[i]) - x[i + 1] for i in range(N - 1)]       # the loop's rows
    cons += [sp.exp(x[0])]                                        # a different row
    on, _ = check(sp.sum(x ** 2), cons, vectorized=True, n_constraints=3)
    u = np.linspace(-1.0, 1.0, N)
    on.set_values(u)
    np.testing.assert_allclose(
        on.constraints(), np.r_[np.sin(u), np.cos(u[:-1]) - u[1:], np.exp(u[0])],
        rtol=1e-12)


def test_interleaved_constraints_keep_their_order():
    """A loop that appends two constraints per step: cos(x_i), then sin(x_i)."""
    x = sp.Variable(N, 1)
    cons = []
    for i in range(N):
        cons.append(sp.cos(x[i]))
        cons.append(sp.sin(x[i]) * x[0])
    # both kinds merge, and the rows are put back in the order of the list
    on, _ = check(sp.sum(x ** 2), cons, vectorized=True, n_constraints=1)
    u = np.linspace(0.2, 1.0, N)
    on.set_values(u)
    np.testing.assert_allclose(on.constraints(),
                               np.c_[np.cos(u), np.sin(u) * u[0]].ravel(), rtol=1e-12)
    J = on.jacobian().toarray()
    np.testing.assert_allclose(J[0::2], np.diag(-np.sin(u)), rtol=1e-12, atol=1e-14)


def test_two_loops_of_constraints():
    x, y = sp.Variable(N, 1), sp.Variable(N, 1)
    cons = [x[i] * y[i] - 1.0 for i in range(N)]
    cons += [sp.exp(x[i]) + y[N - 1 - i] for i in range(N)]
    on, _ = check(chain(x[i] ** 2 + y[i] ** 2 for i in range(N)), cons,
                  vectorized=True, n_constraints=2)
    u = np.linspace(0.2, 1.0, 2 * N)
    on.set_values(u)
    a, b = u[:N], u[N:]
    np.testing.assert_allclose(on.constraints(), np.r_[a * b - 1.0, np.exp(a) + b[::-1]],
                               rtol=1e-12)


def test_loop_of_vector_constraints():
    X = sp.Variable(3, N)
    cons = [sp.exp(X[:, j]) - X[:, (j + 1) % N] for j in range(N)]
    on, _ = check(sp.sum(X ** 2), cons, vectorized=True, n_constraints=1)
    U = np.linspace(-1.0, 1.0, 3 * N).reshape(3, N, order="F")
    X.value = U
    np.testing.assert_allclose(
        on.constraints(), (np.exp(U) - np.roll(U, -1, axis=1)).ravel(order="F"),
        rtol=1e-12)


def test_constraints_that_are_loop_built_sums():
    """Each constraint is a row sum written entry by entry."""
    X = sp.Variable(N, K)
    cons = [chain(X[i, j] ** 2 for j in range(K)) - 1.0 for i in range(N)]
    on, _ = check(sp.sum(X), cons, vectorized=True)
    U = np.linspace(-1.0, 1.0, N * K).reshape(N, K)
    X.value = U
    np.testing.assert_allclose(on.constraints(), (U ** 2).sum(1) - 1.0, rtol=1e-12)


def test_objective_and_constraints_vectorized_together(rng):
    x, y = sp.Variable(N, 1), sp.Variable(N, 1)
    b = rng.standard_normal(N)
    obj = chain((x[i] - b[i]) ** 2 + sp.exp(y[i]) for i in range(N))
    cons = [sp.sin(x[i]) * y[i] for i in range(N)] + [sp.sum(x * y)]
    on, _ = check(obj, cons, vectorized=True, n_constraints=2)
    lam = rng.standard_normal(N + 1)
    u = rng.standard_normal(2 * N)
    on.set_values(u)
    a, c = u[:N], u[N:]
    # Hessian of 0.5 * obj + lam' con, in closed form
    Hxx = np.diag(0.5 * 2.0 - lam[:N] * np.sin(a) * c)
    Hxy = np.diag(lam[:N] * np.cos(a)) + lam[N] * np.eye(N)
    Hyy = np.diag(0.5 * np.exp(c))
    np.testing.assert_allclose(on.hessian(0.5, lam).toarray(),
                               np.block([[Hxx, Hxy], [Hxy, Hyy]]),
                               rtol=1e-10, atol=1e-12)


def test_loop_objective_without_constraints():
    x = sp.Variable(N, 1)
    on, _ = check(chain(sp.cos(x[i]) for i in range(N)), vectorized=True,
                  n_constraints=0)
    assert on.constraints().shape == (0,)
    assert on.jacobian().shape == (0, N)


def test_constant_objective_with_loop_constraints():
    """What sp.compile does: a zero objective and the expression as a constraint."""
    x = sp.Variable(N, 1)
    cons = [sp.cos(x[i]) for i in range(N)]
    on, _ = check(0.0, cons, vectorized=True, n_constraints=1)
    assert on.objective() == 0.0
    np.testing.assert_array_equal(on.gradient(), np.zeros(N))


# ---------------------------------------------------------------------------
# Parameters and constants
# ---------------------------------------------------------------------------

def test_vector_parameter_entries(rng):
    """sum_i p[i] * x[i] ** 2 with p updated after the problem is built."""
    x, p = sp.Variable(N, 1), sp.Parameter(N, 1, value=np.ones(N))
    obj = chain(p[i] * x[i] ** 2 for i in range(N))
    on = sp.Problem(obj, [p[i] * sp.exp(x[i]) for i in range(N)])
    off = sp.Problem(obj, [p[i] * sp.exp(x[i]) for i in range(N)], vectorize=False)
    assert on.vectorized
    u = rng.standard_normal(N)
    off.set_values(u)
    for _ in range(3):
        pv = rng.uniform(0.5, 2.0, N)
        p.value = pv
        for prob in (on, off):
            assert prob.objective() == pytest.approx(pv @ u ** 2, rel=1e-12)
            np.testing.assert_allclose(prob.gradient(), 2 * pv * u, rtol=1e-12)
            np.testing.assert_allclose(prob.constraints(), pv * np.exp(u), rtol=1e-12)
            np.testing.assert_allclose(prob.jacobian().toarray(),
                                       np.diag(pv * np.exp(u)), rtol=1e-12)
            np.testing.assert_allclose(prob.hessian(1.0, np.ones(N)).toarray(),
                                       np.diag(2 * pv + pv * np.exp(u)), rtol=1e-12)


def test_scalar_parameters(rng):
    """One (1, 1) Parameter per term."""
    x = sp.Variable(N, 1)
    ps = [sp.Parameter(1, 1, value=1.0 + i) for i in range(N)]
    prob = sp.Problem(chain(ps[i] * x[i] for i in range(N)))
    assert prob.vectorized
    prob.set_values(rng.standard_normal(N))
    np.testing.assert_allclose(prob.gradient(), 1.0 + np.arange(N), rtol=1e-12)
    theta = rng.standard_normal(N)
    for p, t in zip(ps, theta):
        p.value = t
    np.testing.assert_allclose(prob.gradient(), theta, rtol=1e-12)
    ps[3].value = 7.0  # one parameter of the merged group
    theta[3] = 7.0
    np.testing.assert_allclose(prob.gradient(), theta, rtol=1e-12)


def test_one_parameter_shared_by_every_term():
    x, a = sp.Variable(N, 1), sp.Parameter(1, 1, value=2.0)
    prob = sp.Problem(chain(a * sp.cos(x[i]) + a for i in range(N)),
                      [a * x[i] ** 2 for i in range(N)])
    assert prob.vectorized
    u = np.linspace(0.0, 1.0, N)
    prob.set_values(u)
    for av in (2.0, -0.5, 3.0):
        a.value = av
        assert prob.objective() == pytest.approx(av * np.cos(u).sum() + N * av,
                                                 rel=1e-12)
        np.testing.assert_allclose(prob.gradient(), -av * np.sin(u), rtol=1e-12,
                                   atol=1e-14)
        np.testing.assert_allclose(prob.constraints(), av * u ** 2, rtol=1e-12)


def test_parameters_and_constants_mixed_in_one_group():
    """Some terms scale by a Parameter, the others by a number."""
    x, p = sp.Variable(N, 1), sp.Parameter(1, 1, value=3.0)
    terms = [(p if i % 2 else 2.0) * sp.exp(x[i]) for i in range(N)]
    prob = sp.Problem(chain(terms))
    u = np.linspace(0.0, 1.0, N)
    prob.set_values(u)
    for pv in (3.0, -1.0):
        p.value = pv
        w = np.where(np.arange(N) % 2, pv, 2.0)
        assert prob.objective() == pytest.approx(w @ np.exp(u), rel=1e-12)
        np.testing.assert_allclose(prob.gradient(), w * np.exp(u), rtol=1e-12)


def test_parameter_without_a_value():
    x, p = sp.Variable(N, 1), sp.Parameter(N, 1)
    prob = sp.Problem(chain(p[i] * x[i] for i in range(N)))
    x.value = np.ones(N)
    with pytest.raises(ValueError, match="Parameter .* has no value"):
        prob.objective()
    p.value = np.arange(1.0, N + 1)
    np.testing.assert_allclose(prob.gradient(), np.arange(1.0, N + 1))


def test_matrix_parameter_rows(rng):
    """Row i of a Parameter times x, squared: residuals written one at a time."""
    m = N
    x, A = sp.Variable(4, 1), sp.Parameter(m, 4, value=rng.standard_normal((m, 4)))
    b = rng.standard_normal(m)
    prob = sp.Problem(chain((A[i, :] @ x - b[i]) ** 2 for i in range(m)))
    ref = sp.Problem(chain((A[i, :] @ x - b[i]) ** 2 for i in range(m)),
                     vectorize=False)
    u = rng.standard_normal(4)
    ref.set_values(u)
    for _ in range(2):
        Av = rng.standard_normal((m, 4))
        A.value = Av
        r = Av @ u - b
        for p in (prob, ref):
            assert p.objective() == pytest.approx(r @ r, rel=1e-10)
            np.testing.assert_allclose(p.gradient(), 2 * Av.T @ r, rtol=1e-10)
            np.testing.assert_allclose(p.hessian(1.0, []).toarray(), 2 * Av.T @ Av,
                                       rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_inner_products_with_constant_rows(rng, sparse):
    """sum_i (a_i' x - b_i) ** 2 with each a_i a constant row."""
    m, n = N, 6
    A = rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.6)
    A[:, 0] = 1.0  # no empty rows
    b = rng.standard_normal(m)
    x = sp.Variable(n, 1)
    rows = [sps.csr_matrix(A[i:i + 1]) if sparse else A[i:i + 1] for i in range(m)]
    on, _ = check(chain((rows[i] @ x - b[i]) ** 2 for i in range(m)),
                  [rows[i] @ x for i in range(m)])
    u = rng.standard_normal(n)
    on.set_values(u)
    np.testing.assert_allclose(on.constraints(), A @ u, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(on.gradient(), 2 * A.T @ (A @ u - b), rtol=1e-10)


def test_array_constants_in_the_terms(rng):
    x = sp.Variable(3 * N, 1)
    cs = [rng.uniform(0.5, 1.5, (3, 1)) for _ in range(N)]
    terms = [sp.sum(cs[i] * sp.exp(x[3 * i:3 * i + 3])) for i in range(N)]
    check(chain(terms), [cs[i] * x[3 * i:3 * i + 3] + cs[i] for i in range(N)])


def test_quad_forms_in_a_loop(rng):
    x = sp.Variable(2 * N, 1)
    Q = np.array([[2.0, 0.5], [0.5, 1.0]])
    check(chain(sp.quad_form(x[2 * i:2 * i + 2], Q) for i in range(N)))
    Qs = [np.diag(rng.uniform(0.5, 2.0, 2)) for _ in range(N)]
    check(chain(sp.quad_form(x[2 * i:2 * i + 2], Qs[i]) for i in range(N)))


# ---------------------------------------------------------------------------
# The Python API around the pass
# ---------------------------------------------------------------------------

def test_vectorize_keyword():
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    cons = [sp.exp(x[i]) for i in range(N)]

    assert sp.Problem(e, cons).vectorized is True  # on by default
    assert sp.Problem(e, cons, vectorize=True).vectorized is True
    assert sp.Problem(e, cons, False).vectorized is False  # positional
    off = sp.Problem(e, cons, vectorize=False)
    assert off.vectorized is False and n_engine_constraints(off) == N
    assert sp.Problem(e, cons, vectorize=1).vectorized is True  # truthy values
    assert sp.Problem(e, cons, vectorize=0).vectorized is False

    assert sp.compile(e).vectorized is True
    assert sp.compile(e, vectorize=False).vectorized is False
    assert sp.compile(e, False).vectorized is False
    assert sp.CompiledExpression(e).vectorized is True
    assert sp.CompiledExpression(e, vectorize=False).vectorized is False


def test_node_counts():
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    on = sp.Problem(e)
    before, after = on._n_nodes
    # x, then an index and a cos per term, and the adds between the terms
    assert before == 1 + 2 * N + (N - 1)
    assert after < K < before  # a handful of nodes, whatever N is
    assert sp.Problem(sp.sum(sp.cos(x)))._n_nodes == (3, 3)
    assert _C.count_nodes([]) == 0
    with pytest.raises(TypeError):
        _C.count_nodes(None)


def test_expression_can_be_compiled_again():
    """The pass rewrites the engine's graph, never the Python expression."""
    x = sp.Variable(N, 1)
    e = chain(sp.cos(x[i]) for i in range(N))
    u = np.linspace(0.0, 1.0, N)
    x.value = u
    probs = [sp.Problem(e, [e]), sp.Problem(e, [e], vectorize=False),
             sp.Problem(e + 1.0, [sp.exp(e)]), sp.Problem(e, [e])]
    fn = sp.compile(e)
    for prob in probs[:2] + probs[3:]:
        assert prob.objective() == pytest.approx(np.cos(u).sum(), rel=1e-12)
        np.testing.assert_allclose(prob.jacobian().toarray(), [-np.sin(u)],
                                   rtol=1e-12)
    assert probs[2].objective() == pytest.approx(np.cos(u).sum() + 1.0, rel=1e-12)
    np.testing.assert_allclose(fn.forward(), [[np.cos(u).sum()]], rtol=1e-12)


def test_new_points_and_cached_results(rng):
    x = sp.Variable(N, 1)
    prob = sp.Problem(chain(sp.cos(x[i]) for i in range(N)),
                      [sp.exp(x[i]) for i in range(N)])
    points = [rng.standard_normal(N) for _ in range(3)]
    for u in points + points[::-1]:
        prob.set_values(u)
        np.testing.assert_allclose(prob.jacobian().toarray(), np.diag(np.exp(u)),
                                   rtol=1e-12)  # before the forwards
        np.testing.assert_allclose(prob.gradient(), -np.sin(u), rtol=1e-12)
        assert prob.objective() == pytest.approx(np.cos(u).sum(), rel=1e-12)
        np.testing.assert_allclose(prob.constraints(), np.exp(u), rtol=1e-12)
    con = prob.constraints()
    assert prob.constraints() is con and not con.flags.writeable
    assert not prob.gradient().flags.writeable


def test_loop_over_one_of_several_variables():
    """The loop touches x only; the problem also uses a and B."""
    a, x, B = sp.Variable(5, 1), sp.Variable(N, 1), sp.Variable(2, 3)
    on, _ = check(chain(sp.cos(x[i]) for i in range(N)) + sp.sum(a ** 2),
                  [sp.exp(x[i]) for i in range(N)] + [sp.sum(B)],
                  vectorized=True, n_constraints=2)
    assert on.variables == [a, x, B]
    J = on.jacobian()
    assert J.shape == (N + 1, N + 11)
    np.testing.assert_array_equal(J[:N].nonzero()[1], 5 + np.arange(N))
    assert on.hessian(1.0, np.ones(N + 1)).shape == (N + 11, N + 11)


def test_variable_without_a_value():
    x = sp.Variable(N, 1)
    prob = sp.Problem(chain(sp.cos(x[i]) for i in range(N)))
    with pytest.raises(ValueError, match="Variable .* has no value"):
        prob.objective()
    x.value = np.zeros(N)
    assert prob.objective() == pytest.approx(N)


@pytest.mark.filterwarnings("ignore::sparsediffpy.PerformanceWarning")
def test_long_loop():
    """Thousands of terms: deeper than the recursion limit, in Python and in C."""
    n = 6000
    assert n > sys.getrecursionlimit()
    x = sp.Variable(n, 1)
    e = chain(sp.cos(x[i]) for i in range(n))
    prob = sp.Problem(e, [x[i] * x[i - 1] for i in range(n)])
    assert prob.vectorized and n_engine_constraints(prob) == 1
    assert prob._n_nodes[0] > 5 * n and prob._n_nodes[1] < 20
    u = np.linspace(-1.0, 1.0, n)
    prob.set_values(u)
    assert prob.objective() == pytest.approx(np.cos(u).sum(), rel=1e-12)
    np.testing.assert_allclose(prob.gradient(), -np.sin(u), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(prob.constraints(), u * np.roll(u, 1), rtol=1e-12)
    J = prob.jacobian()
    assert J.shape == (n, n) and J.nnz == 2 * n
    np.testing.assert_allclose(J.diagonal(), np.roll(u, 1), rtol=1e-12)
    H = prob.hessian(1.0, np.zeros(n))
    np.testing.assert_allclose(H.diagonal(), -np.cos(u), rtol=1e-12)
