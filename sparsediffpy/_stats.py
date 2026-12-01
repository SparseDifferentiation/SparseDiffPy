"""Where the time went: Python interface versus C engine, per phase."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Timing:
    """Time of one phase, in seconds.

    ``engine`` is the time inside the C engine's own routines and ``python``
    is everything else: the Python code and the bindings around them.
    ``calls`` counts real evaluations; a result served from the cache is not
    a call and takes no time here.
    """

    calls: int = 0
    python: float = 0.0
    engine: float = 0.0

    @property
    def total(self):
        """python + engine."""
        return self.python + self.engine


@dataclass(frozen=True)
class ProblemStats:
    """A snapshot of a problem's timings; ``print`` it for a table.

    ``build`` is the time spent in SparseDiffPy's operators and atoms creating
    the expressions the problem uses, before the problem existed. ``setup`` is
    the ``Problem(...)`` call. The other fields are the problem's methods,
    accumulated over all calls so far. A method is not charged for what it
    needs from another one (``hessian`` does not include ``jacobian``).
    """

    build: Timing
    setup: Timing
    objective: Timing
    gradient: Timing
    constraints: Timing
    jacobian: Timing
    hessian: Timing
    _compiled: bool = False  # made by compile(): constraints is forward()

    def _rows(self):
        """(name, Timing) for every phase, in table order."""
        return [(f.name, getattr(self, f.name)) for f in fields(self)
                if f.name != "_compiled"]

    @property
    def python(self):
        """Total seconds outside the engine."""
        return sum(t.python for _, t in self._rows())

    @property
    def engine(self):
        """Total seconds inside the engine."""
        return sum(t.engine for _, t in self._rows())

    def _table(self, names=None):
        """The table's lines, for all phases or only those in names.

        The times are in the largest of s, ms and us that keeps digits.
        """
        total = self.python + self.engine
        unit, scale = ("s", 1) if total >= 0.1 else (
            ("ms", 1e3) if total >= 1e-4 else ("us", 1e6))
        labels = {"build": "build expressions"}
        if self._compiled:
            labels["constraints"] = "forward"
        lines = [f"  {'':<18}{'calls':>7}{f'python ({unit})':>13}"
                 f"{f'engine ({unit})':>13}"]
        for name, t in self._rows():
            once = name in ("build", "setup")  # not a method: no call count
            if names is not None and name not in names:
                continue
            if not once and t.calls == 0:
                continue  # never evaluated
            calls = "" if once else str(t.calls)
            engine = "" if name == "build" else f"{scale * t.engine:.3f}"
            lines.append(f"  {labels.get(name, name):<18}{calls:>7}"
                         f"{scale * t.python:>13.3f}{engine:>13}".rstrip())
        if names is None:
            lines.append(f"  {'total':<18}{'':>7}{scale * self.python:>13.3f}"
                         f"{scale * self.engine:>13.3f}")
            if total > 0:
                share = round(100 * self.python / total)
                lines.append(f"  {'':<18}{'':>7}{f'{share}%':>13}"
                             f"{f'{100 - share}%':>13}")
        return lines

    def __str__(self):
        return "\n".join(self._table())
