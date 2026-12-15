# SparseDiffPy

Sparse Jacobians and Hessians of nonlinear expressions, computed by
[SparseDiffEngine](https://github.com/SparseDifferentiation/SparseDiffEngine),
a C library that works out the sparsity pattern once and then only computes
the structural nonzeros. Results are `scipy.sparse.csr_matrix`.

## Installation

```bash
pip install sparsediffpy
```

From source: `git clone --recursive https://github.com/SparseDifferentiation/SparseDiffPy && pip install -e SparseDiffPy`.

## Quick start

```python
import numpy as np
import sparsediffpy as sp

x = sp.Variable(3, 1)          # shapes are always 2-D: (rows, cols)

f = sp.exp(x) + 2.0 * x        # build an expression with operators and sp.* atoms
fn = sp.compile(f)             # analyze sparsity once

x.value = [1.0, 2.0, 3.0]
print(fn.forward())            # [[4.718] [11.389] [26.086]], shaped like f
print(fn.jacobian().toarray()) # diag(exp(x) + 2), a 3x3 csr_matrix
print(fn.hessian(np.ones(3)))  # Hessian of w' f(x) for weights w
```

A variable holds its own value: assign `x.value` to choose the point, and every
expression compiled from `x` is evaluated there. Evaluating while a variable has no
value raises an error. Reading `x.value` gives a read-only copy (`None` before it is
set), so assign to `x.value` to change it.

Shapes are always 2-D, `(rows, cols)`, and both are always given: a column is
`sp.Variable(3, 1)` and a row is `sp.Variable(1, 3)`. `forward()` has the shape of `f`, `jacobian()` has shape
`(f.size, n_vars)` and `hessian(w)` has shape `(n_vars, n_vars)`, where `n_vars` is
the total size of the variables in `f`. Values must have the exact shape of what
they set: `x.value` takes an array shaped like `x`, and `hessian(w)` takes `w`
shaped like `f` (for vectors a 1-D array also works).

**Several variables** are stacked in the order they were created, whatever the
order they appear in the expression, so rewriting an expression never moves a
column. Variables the expression does not use are left out. `fn.variables` lists
the variables in stacking order:

```python
import numpy as np
import sparsediffpy as sp

x = sp.Variable(2, 1)
Y = sp.Variable(2, 2)
fn = sp.compile(Y @ x)          # fn.variables == [x, Y], fn.n_vars == 6

x.value = [1.0, 2.0]
Y.value = [[3.0, 4.0], [5.0, 6.0]]
J = fn.jacobian()               # columns 0-1 belong to x, columns 2-5 to Y
u = fn.get_values()             # [1. 2. 3. 5. 4. 6.]: x, then Y column by column
fn.set_values(2 * u)            # set all variables from one flat vector
print(Y.value)                  # [[6. 8.] [10. 12.]]
```

Flat vectors (`set_values`, `get_values`, the rows of the Jacobian) are 1-D and
column-major within each variable. A variable can be used in several compiled
expressions or problems; each stacks its own variables, and setting the variable's
value moves the point of all of them.

**Parameters** are data you can change without recompiling:

```python
import numpy as np
import sparsediffpy as sp

x = sp.Variable(3, 1)
A = sp.Parameter(2, 3, value=np.ones((2, 3)))
fn = sp.compile(sp.sin(A @ x))

x.value = [0.1, 0.2, 0.3]
J1 = fn.jacobian().copy()                # keep this Jacobian (see below)
A.value = np.arange(6.0).reshape(2, 3)   # no recompile needed
J2 = fn.jacobian()
```

`jacobian()` and `hessian(w)` each return the same `csr_matrix` on every call. Its
sparsity pattern is fixed and its values are refreshed in place, so an evaluation
builds and copies nothing. The next evaluation overwrites the values: call `.copy()`
on a result you want to keep, as for `J1` above.

## Using it in a solver

`sp.Problem(objective, constraints)` exposes the callbacks NLP solvers ask for:
`objective()`, `gradient()`, `constraints()`, `jacobian()` and the Lagrangian
Hessian `hessian(obj_factor, lagrange)` = `obj_factor * H_f + sum_i lagrange_i * H_gi`.
Like `compile`, everything is evaluated at the variables' current values, and
`prob.variables` lists them in stacking order. A solver callback sets the flat point
with `prob.set_values(u)` and then asks for what it needs, in any order. Each stage
runs once per point and set of parameter values, also when the same values are set
again, and its result is a
read-only array. As with `compile`, `jacobian()` and `hessian(...)` each reuse one
`csr_matrix`, so copy a result that has to survive the next evaluation. Here it
drives SciPy:

```python
import numpy as np
from scipy.optimize import NonlinearConstraint, minimize

import sparsediffpy as sp

# minimize  sum(exp(x) - c * x)   subject to   ||x||^2 <= 1
x = sp.Variable(4, 1)
c = np.array([[1.0], [2.0], [3.0], [4.0]])   # constants are 2-D, like variables
prob = sp.Problem(sp.sum(sp.exp(x) - c * x), [sp.sum(x ** 2)])

def at(u, method, *args):  # evaluate prob.method(*args) at the flat point u
    prob.set_values(u)
    return getattr(prob, method)(*args)

# SciPy keeps the matrices of earlier points, so the callbacks return copies
con = NonlinearConstraint(lambda u: at(u, "constraints"), -np.inf, 1.0,
                          jac=lambda u: at(u, "jacobian").copy(),
                          hess=lambda u, v: at(u, "hessian", 0.0, v).copy())
res = minimize(lambda u: at(u, "objective"), np.zeros(4),
               jac=lambda u: at(u, "gradient"),
               hess=lambda u: at(u, "hessian", 1.0, [0.0]).copy(),
               method="trust-constr", constraints=con)
print(res.x)  # approx. [0. 0.289 0.549 0.784], on the boundary ||x|| = 1
```

## Write array operations, not loops

Every operation is a node in the expression graph, so a model written one
entry at a time gets a few nodes per entry and is slower to compile and to
differentiate than the same model written with array operations:

```python
e = x[0] ** 2
for i in range(1, n):
    e = e + x[i] ** 2      # slow: a few nodes per entry

e = sp.sum(x ** 2)         # fast: three nodes for any n
```

`sp.compile` and `sp.Problem` raise a `sp.PerformanceWarning` when more than
500 single entries (`x[i]` or `X[i, j]`) are indexed out of arrays. If the
model really has to be written that way, silence it with
`warnings.filterwarnings("ignore", category=sp.PerformanceWarning)`.

### Vectorization of loops

A model that is written entry by entry anyway is repaired by the engine where
it can be. Before the sparsity analysis, `sp.compile` and `sp.Problem` merge
expressions that look alike into array operations: the terms of a sum, the
arguments of an `hstack`, and the constraints of a problem. The loop above
becomes `sp.sum(x ** 2)`, and a list of scalar constraints written in a loop
becomes one vector constraint.

```python
prob = sp.Problem(e, [sp.cos(x[i]) - x[i + 1] for i in range(n - 1)])
prob.vectorized            # True: the engine merged something

prob = sp.Problem(e, constraints, vectorize=False)   # keep the graph as written
fn = sp.compile(e, vectorize=False)
```

- The pass is on by default. It does not change the shape of any result or the
  order of the constraints, but it changes the order of summation, so values
  agree with `vectorize=False` to rounding only.
- Fewer than 8 like expressions are left as written, so code that already uses
  array operations is not touched.
- `vectorized` (on a `Problem` and on a compiled expression) says whether
  anything was merged. When the pass ran, the `PerformanceWarning` says so
  too, with the number of expressions that were merged. It is still raised,
  because building the expression entry by entry in Python remains slow.
- Not everything is merged. A recurrence where each step uses the previous one
  has nothing to merge, and the entries of a `vstack` are not merged (those of
  an `hstack` are).

## Timing

`prob.stats` (and `fn.stats` for a compiled expression) reports where the time
went so far, split into the Python interface and the C engine:

```python
print(prob.stats)
```

```
                      calls   python (s)   engine (s)
  build expressions                0.104
  setup                            0.055        2.401
  objective              20        0.000        0.015
  gradient               20        0.000        2.655
  constraints            20        0.000        0.000
  jacobian               20        0.000        0.000
  hessian                20        0.000        1.810
  total                            0.160        6.881
                                      2%          98%
```

`engine` is the time inside the engine's own routines and `python` is everything
around them, the bindings included. `build expressions` is the time spent in
SparseDiffPy's operators and functions creating the expressions the problem uses,
and `setup` is the `sp.Problem(...)` or `sp.compile(...)` call. The other rows are
the methods, summed over the calls that did real work: a result served from the
cache is not a call. A method is not charged for what it needs from another one,
so the `hessian` row does not include the Jacobian it relies on.

The table is in seconds, or in ms or us when the smaller of the two totals is
small. The same numbers
are available as fields, always in seconds: `prob.stats.hessian.python`,
`.engine` and `.calls` for each row (`build`, `setup`, `objective`, `gradient`,
`constraints`, `jacobian`, `hessian`), and `prob.stats.python` and
`prob.stats.engine` for the totals. `prob.stats` is a snapshot; read it again for
newer numbers.

## Supported operations

- **Operators:** `+ - * @ **`, `/` by a constant, `.T`, and indexing with ints, slices and integer lists: `x[1:3]` on a
  vector, `X[0, :]` or `X[[0, 2], 1]` on a matrix (a matrix always takes two indices).
  Scalars, rows and columns broadcast. NumPy arrays and `scipy.sparse` matrices are accepted as
  constants; like every expression they must be 2-D, so pass `a[:, None]` or `a[None, :]` for a 1-D `a`.
- **Elementwise:** `sin cos tan exp log sinh tanh asinh atan atanh logistic normal_cdf entr xexp power atan2`.
- **Affine:** `sum prod reshape broadcast hstack vstack trace diag_vec index_flat`.
- **Other:** `quad_form quad_over_lin rel_entr`.

`log`, `tan`, `atanh`, `entr`, `atan2`, `rel_entr`, `quad_over_lin` and `prod`
currently need plain Variables as arguments (an engine limitation).

The low-level C bindings remain available as `sparsediffpy._sparsediffengine`.

## Free-threaded Python

Wheels are published for free-threaded CPython 3.14 (`cp314t`) as well as the
default builds. There is no `cp313t` wheel because NumPy ships none from 2.5
onwards, so that build would have to compile NumPy from source.

The extension declares that it does not need the GIL, so importing it leaves
free threading enabled. Problems that share no variable or parameter can be
built and evaluated concurrently from different threads: the engine keeps no mutable global state,
every problem and expression owns its own buffers, and all inputs and outputs
are copied at the boundary. This assumes a default build, since
`SP_TRACK_MEMORY` adds global allocation counters that are not thread-safe.
Variables and parameters can be created from several threads at once.

A single problem or expression capsule is **not** thread-safe. Do not call into
the same problem from two threads at once, do not set a variable or parameter
while another thread evaluates a problem that uses it, and do not share expression
capsules between problems that are evaluated concurrently. Note that `expr::refcount` is
a plain `int`, so breaking this rule corrupts the heap rather than merely
interleaving calls, as it would under the GIL.

## License

Apache License 2.0
