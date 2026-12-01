"""Expression graph: leaves (Variable/Parameter/Constant) and operators.

Every non-leaf is a generic ``Node(make, args, shape)``: ``make`` receives the
C capsules of ``args`` and returns the node's own capsule. Shapes are always
2-D ``(d1, d2)`` and values are flattened column-major, like the C engine.
"""

import functools
import itertools
import numbers
import threading
from time import perf_counter

import numpy as np
import scipy.sparse as sps

from sparsediffpy import _sparsediffengine as _C


class DimensionError(ValueError):
    """Raised when a value has the wrong number of elements."""


def _check_shape(d1, d2):
    """Return (d1, d2) as a tuple of positive Python ints, or raise."""
    if not all(isinstance(d, (int, np.integer)) for d in (d1, d2)):
        raise TypeError(f"Shape dimensions must be integers, got ({d1!r}, {d2!r})")
    if d1 <= 0 or d2 <= 0:
        raise ValueError(f"Shape dimensions must be positive, got ({d1}, {d2})")
    shape = (int(d1), int(d2))
    _check_size(shape)
    return shape


_MAX_SIZE = 2**31 - 1  # the engine stores sizes as C int


def _check_size(shape):
    """Raise if a shape has more entries than the engine can index."""
    if shape[0] * shape[1] > _MAX_SIZE:
        raise ValueError(f"Shape {shape} has {shape[0] * shape[1]} entries; "
                         f"the engine supports at most {_MAX_SIZE}")


def _check_sparse_size(shape, nnz):
    """Raise if a sparse matrix has more rows, columns or nonzeros than that."""
    if max(*shape, nnz) > _MAX_SIZE:
        raise ValueError(f"Sparse matrix of shape {shape} with {nnz} nonzeros; "
                         f"the engine supports at most {_MAX_SIZE} rows, "
                         f"columns and nonzeros")


def _timed(fn):
    """Charge the wall time of fn to the expression it returns.

    For the functions users call to build expressions. A problem adds up
    ``_build_time`` over its nodes to report how long they took to build.
    A timed function must not call another timed one, or that time would be
    counted twice: inside the package use the untimed ``_neg``, ``_pow``,
    ``_broadcast`` and ``_index_flat``.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        out = fn(*args, **kwargs)
        out._build_time += perf_counter() - start
        return out
    return wrapper


class Expression:
    """Base class for all expressions. Supports + - * @ ** [] and .T."""

    __array_ufunc__ = None  # make NumPy defer to our reflected operators
    shape = None
    args = ()
    _build_time = 0.0  # seconds spent creating this expression, see _timed

    @property
    def size(self):
        """Number of entries, d1 * d2."""
        return self.shape[0] * self.shape[1]

    @property
    @_timed
    def T(self):
        """Transpose."""
        return Node(_C.make_transpose, [self], self.shape[::-1])

    @_timed
    def __add__(self, other):
        return _add(self, cast_to_const(other))

    @_timed
    def __radd__(self, other):
        return _add(cast_to_const(other), self)

    @_timed
    def __sub__(self, other):
        return _add(self, _neg(cast_to_const(other)))

    @_timed
    def __rsub__(self, other):
        return _add(cast_to_const(other), _neg(self))

    @_timed
    def __neg__(self):
        return _neg(self)

    @_timed
    def __mul__(self, other):
        return _mul(self, cast_to_const(other))

    @_timed
    def __rmul__(self, other):
        return _mul(cast_to_const(other), self)

    @_timed
    def __truediv__(self, other):
        """self / c for a constant c (a number or array), as self * (1 / c)."""
        if isinstance(other, Expression) or sps.issparse(other):
            raise TypeError("Can only divide by a constant number or dense array; "
                            "for an expression d use x * d ** -1")
        c = np.asarray(other, dtype=np.float64)
        if np.any(c == 0):
            raise ZeroDivisionError("division of an expression by zero")
        return _mul(self, cast_to_const(1.0 / c))

    @_timed
    def __matmul__(self, other):
        return _matmul(self, cast_to_const(other))

    @_timed
    def __rmatmul__(self, other):
        return _matmul(cast_to_const(other), self)

    @_timed
    def __pow__(self, p):
        return _pow(self, p)

    @_timed
    def __getitem__(self, key):
        return _index(self, key)

    def __iter__(self):
        # Without this, Python would iterate via __getitem__ until IndexError.
        raise TypeError("Expressions are not iterable; index with x[i, j] or "
                        "pass a list of expressions")


class Node(Expression):
    """An operation: ``make(*child_capsules)`` builds its C capsule."""

    def __init__(self, make, args, shape):
        self.make = make
        self.args = tuple(args)
        self.shape = tuple(shape)
        _check_size(self.shape)


class _Index(Node):
    """An indexing node, tagged so compile can count entry-by-entry indexing."""


class Constant(Expression):
    """Fixed dense or scipy.sparse data.

    A sparse value is stored as CSR, so it may have more than INT_MAX entries
    as long as its nonzeros fit. It can then only be the matrix of a matmul or
    quad_form; any other use needs it dense and fails when compiled.
    """

    def __init__(self, value):
        if value is None:
            raise TypeError("Constant value cannot be None")
        if sps.issparse(value):
            self.value = sps.csr_matrix(value, dtype=np.float64)
            self.shape = tuple(int(d) for d in self.value.shape)
            if 0 in self.shape:
                raise ValueError(f"Shape dimensions must be positive, got {self.shape}")
            _check_sparse_size(self.shape, self.value.nnz)
        else:
            value = np.asarray(value, dtype=np.float64)
            if value.size == 1:
                value = value.reshape(1, 1)
            elif value.ndim != 2:
                raise ValueError(
                    f"Constants must be scalars or 2-D arrays, (n, 1) or (1, n); "
                    f"got shape {value.shape}. Use a[:, None] or a[None, :].")
            self.value = value
            self.shape = _check_shape(*self.value.shape)

    def dense(self):
        """The value as a dense array."""
        return self.value.toarray() if sps.issparse(self.value) else self.value


_leaf_ids = itertools.count()
_leaf_id_lock = threading.Lock()


def _next_leaf_id():
    """A new id, larger than every earlier one, also across threads."""
    with _leaf_id_lock:
        return next(_leaf_ids)


class _Leaf(Expression):
    """What Variable and Parameter share: a shape, a creation id and a value."""

    def __init__(self, d1, d2):
        self.shape = _check_shape(d1, d2)
        self._id = _next_leaf_id()  # creation order: decides the stacking
        self._flat = None
        self._version = 0  # bumped when the value changes; problems compare it

    @property
    def value(self):
        """The current value, shaped like the leaf, or None if it was never set."""
        if self._flat is None:
            return None
        return _read_only_copy(self._flat.reshape(self.shape, order="F"))

    @value.setter
    def value(self, val):
        self._set_flat(_flatten_shaped(val, self.shape))

    def _set_flat(self, flat):
        """Set the value from a column-major flat array, copying it.

        Setting the value it already has changes nothing, so problems keep
        what they computed with it.
        """
        if self._flat is None:
            self._flat = flat.copy()
        elif np.array_equal(flat, self._flat):
            return
        else:
            self._flat[:] = flat
        self._version += 1


class Variable(_Leaf):
    """A (d1, d2) block of unknowns.

    A variable holds its own value. A compiled expression or problem stacks
    the variables it uses in the order they were created, whatever the order
    they appear in the expression; see its ``variables`` attribute.
    """


class Parameter(_Leaf):
    """(d1, d2) data that can change without recompiling."""

    def __init__(self, d1, d2, value=None):
        super().__init__(d1, d2)
        self._symmetric = False  # set by quad_form; the engine assumes Q = Q'
        if value is not None:
            self.value = value

    def _set_flat(self, flat):
        if self._symmetric:
            _check_symmetric(flat, self.shape)
        super()._set_flat(flat)


def _check_symmetric(flat, shape):
    """Raise unless the column-major ``flat`` is a symmetric matrix of ``shape``."""
    M = flat.reshape(shape, order="F")
    if not np.allclose(M, M.T):
        raise ValueError("Parameter used in quad_form must be symmetric")


def _flatten_shaped(val, shape):
    """Flatten a value of shape ``shape`` column-major.

    Also accepts a 1-D array for a vector shape (n, 1) or (1, n), and a scalar
    for (1, 1). Any other shape raises, even with the right element count.
    """
    if val is None:
        raise TypeError("value cannot be None")
    arr = np.asarray(val, dtype=np.float64)
    if not (arr.shape == shape
            or (arr.ndim == 0 and shape == (1, 1))
            or (arr.ndim == 1 and min(shape) == 1
                and arr.size == shape[0] * shape[1])):
        raise DimensionError(f"expected shape {shape}, got {arr.shape}")
    return arr.ravel(order="F")


def _read_only_copy(arr):
    """A copy of arr that raises on assignment (edits would be silently lost)."""
    arr = arr.copy()
    arr.flags.writeable = False
    return arr


def _flatten_vector(val, n, name):
    """Return ``val`` as a float64 1-D array of exactly n entries."""
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim != 1 or arr.size != n:
        raise DimensionError(f"{name} must be a 1-D array of {n} elements, "
                             f"got shape {arr.shape}")
    return arr


def cast_to_const(value):
    """Return ``value`` as an Expression, wrapping non-Expressions in a Constant."""
    return value if isinstance(value, Expression) else Constant(value)


def _is_data(e):
    """Whether e is data (Constant or Parameter) rather than a function of x."""
    return isinstance(e, (Constant, Parameter))


def _broadcast_shape(a, b):
    """Shape of a op b when scalars, rows and columns broadcast, or raise."""
    out = []
    for da, db in zip(a, b):
        if da != db and 1 not in (da, db):
            raise ValueError(f"Cannot broadcast shapes {a} and {b}")
        out.append(max(da, db))
    return tuple(out)


@_timed
def broadcast(x, shape):
    """Broadcast a scalar, row or column expression to ``shape``."""
    x, shape = cast_to_const(x), _check_shape(*shape)
    if x.shape == shape:
        return x
    if _broadcast_shape(x.shape, shape) != shape:
        raise ValueError(f"Cannot broadcast {x.shape} to {shape}")
    if isinstance(x, Constant):
        return Constant(np.broadcast_to(x.dense(), shape))
    return Node(lambda c: _C.make_broadcast(c, *shape), [x], shape)


_broadcast = broadcast.__wrapped__  # untimed, for use inside timed functions


def _neg(x):
    """-x."""
    return Node(_C.make_neg, [x], x.shape)


def _pow(x, p):
    """Elementwise x ** p for a constant number p."""
    if not isinstance(p, numbers.Real):
        raise TypeError("Exponent must be a constant number")
    return Node(lambda c: _C.make_power(c, float(p)), [x], x.shape)


def _add(a, b):
    """a + b, broadcasting both operands to the common shape first."""
    shape = _broadcast_shape(a.shape, b.shape)
    return Node(_C.make_add, [_broadcast(a, shape), _broadcast(b, shape)], shape)


def _mul(a, b):
    """Elementwise a * b.

    A data operand (constant or parameter) uses the engine's scalar or vector
    scaling atoms; two functions of x use the general product.
    """
    if _is_data(b) and not _is_data(a):
        a, b = b, a  # put the constant/parameter operand (if any) first
    if _is_data(a) and a.shape == (1, 1):
        return Node(_C.make_param_scalar_mult, [a, b], b.shape)
    shape = _broadcast_shape(a.shape, b.shape)
    a, b = _broadcast(a, shape), _broadcast(b, shape)
    make = _C.make_param_vector_mult if _is_data(a) else _C.make_multiply
    return Node(make, [a, b], shape)


def _matmul(a, b):
    """a @ b: data times a function of x (either side), or two functions of x."""
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Matmul shape mismatch: {a.shape} @ {b.shape}")
    shape = (a.shape[0], b.shape[1])
    if _is_data(a):
        return Node(_matmul_with_data(_C.make_left_matmul, a), _data_args(a, b),
                    shape)
    if _is_data(b):
        return Node(_matmul_with_data(_C.make_right_matmul, b), _data_args(b, a),
                    shape)
    return Node(_C.make_matmul, [a, b], shape)


def _data_args(data, x):
    """Children of a data matmul: a Parameter is a child, a Constant is baked in."""
    return [data, x] if isinstance(data, Parameter) else [x]


def _matmul_with_data(make, A):
    """Return make(child) / make(param, child) for a constant/parameter A."""
    m, n = A.shape
    if isinstance(A, Parameter):
        return lambda p, c: make(p, c, "dense", None, m, n)
    if sps.issparse(A.value):
        V = A.value
        return lambda c: make(None, c, "sparse", V.data, V.indices.astype(np.int32),
                              V.indptr.astype(np.int32), m, n)
    data = np.ascontiguousarray(A.value).ravel()  # row-major
    return lambda c: make(None, c, "dense", data, m, n)


@_timed
def index_flat(x, flat_indices, shape):
    """Gather entries of ``x`` by column-major flat indices into ``shape``."""
    x = cast_to_const(x)
    idx = np.asarray(flat_indices).ravel()
    if idx.size and not np.issubdtype(idx.dtype, np.integer):
        raise TypeError(f"flat indices must be integers, got dtype {idx.dtype}")
    shape = _check_shape(*shape)
    if idx.size != shape[0] * shape[1]:
        raise ValueError(f"{idx.size} indices do not fill shape {shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= x.size):
        raise IndexError(f"flat index out of range for size {x.size}")
    idx = idx.astype(np.int32)  # safe now that all are in range; also copies
    return _Index(lambda c: _C.make_index(c, shape[0], shape[1], idx), [x], shape)


_index_flat = index_flat.__wrapped__  # untimed, for use inside timed functions


def _axis_indices(key, n):
    """Positions along an axis of length n chosen by an int, slice or int list."""
    if isinstance(key, (bool, np.bool_)):  # bool subclasses int; x[True] is not x[1]
        raise IndexError("Boolean indices are not supported; use integer indices")
    if isinstance(key, (int, np.integer)):
        if not -n <= key < n:
            raise IndexError(f"Index {key} out of range for axis of length {n}")
        return np.array([key % n])
    if isinstance(key, slice):
        return np.arange(n)[key]
    if isinstance(key, (list, np.ndarray)):
        key = np.asarray(key)
        if key.ndim != 1 or not np.issubdtype(key.dtype, np.integer):
            raise IndexError("Index arrays must be 1-D with integer entries "
                             f"(got shape {key.shape}, dtype {key.dtype})")
        if key.size and (key.min() < -n or key.max() >= n):
            raise IndexError(f"Index out of range for axis of length {n}")
        return key % n
    raise IndexError(f"Unsupported index type: {type(key).__name__}")


def _index(x, key):
    """x[i, j] on anything; x[i] only on vectors, where it indexes along the axis."""
    d1, d2 = x.shape
    if isinstance(key, tuple):
        if len(key) != 2:
            raise IndexError(
                f"Expected 2 indices for shape {x.shape}, got {len(key)}")
        rows, cols = _axis_indices(key[0], d1), _axis_indices(key[1], d2)
        flat = (rows[:, None] + cols[None, :] * d1).ravel(order="F")
        return _index_flat(x, flat, (rows.size, cols.size))
    if d1 > 1 and d2 > 1:
        raise IndexError(f"A single index on shape {x.shape} is ambiguous; "
                         "use X[i, j], X[i, :] or X[:, j]")
    flat = _axis_indices(key, x.size)
    return _index_flat(x, flat, (1, flat.size) if d1 == 1 else (flat.size, 1))
