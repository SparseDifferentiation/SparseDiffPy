import numpy as np
import pytest

from sparsediffpy import _compile


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def count_calls(monkeypatch, name):
    """Count calls to the engine function `name` as seen from _compile."""
    calls, real = [], getattr(_compile._C, name)

    def counted(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(_compile._C, name, counted)
    return calls


def check_derivatives(fn, x0, w, h=1e-6, rtol=1e-5, atol=1e-6):
    """Check fn.jacobian() and fn.hessian(w) against central differences."""
    x0 = np.asarray(x0, dtype=np.float64)

    def at(x, f):
        fn.set_values(x)
        return f()

    def jac(x):
        return at(x, fn.jacobian).toarray()

    J = jac(x0)
    w = np.asarray(w, dtype=np.float64).ravel(order="F")
    W = w.reshape(fn.shape, order="F")  # hessian() takes weights shaped like f
    H = at(x0, lambda: fn.hessian(W)).toarray()
    J_fd = np.zeros_like(J)
    H_fd = np.zeros_like(H)
    for j in range(x0.size):
        e = np.zeros_like(x0)
        e[j] = h
        df = at(x0 + e, fn.forward) - at(x0 - e, fn.forward)
        J_fd[:, j] = df.ravel(order="F") / (2 * h)
        H_fd[:, j] = (jac(x0 + e) - jac(x0 - e)).T @ w / (2 * h)
    fn.set_values(x0)
    np.testing.assert_allclose(J, J_fd, rtol=rtol, atol=atol, err_msg="Jacobian")
    np.testing.assert_allclose(H, H_fd, rtol=rtol, atol=atol, err_msg="Hessian")
