"""Check that each factor of a generated-program experiment survived.

Comparisons that changed only an upstream stage cannot answer a question
about the consumer. Different code only permits a later measurement. It
provides no timing or approval and need not imply a semantic difference.
"""

from dataclasses import dataclass

from ._experience_store import encode, sha
from .program_aliases import Program, representatives


def _check(valid):
    if not valid:
        raise ValueError("unverified intervention or control")


@dataclass(frozen=True)
class Pipeline:
    """Ordered device programs for a single predeclared experimental cell."""

    name: str
    stages: tuple[Program, ...]

    def __post_init__(self):
        _check(type(self.stages) is tuple and 1 <= len(self.stages) <= 16)
        _check(all(type(s) is Program for s in self.stages))
        _check(len({p.name for p in self.stages}) == len(self.stages))
        # Reuse the same bounded identifier contract as the binary ledger.
        Program(self.name, b"stage", b"key")


def inspect(
    base: Pipeline, pairs: tuple[tuple[Pipeline, Pipeline], ...], *, stage: str
):
    """Compare probe-only and probe-plus-change cells to one held control.

    Reject cross-ABI reuse. The requested stage must differ from the
    original in both arms. Every other stage must be byte-identical
    between the paired arms. Repeated probe bodies cannot establish a
    contrast between probe implementations, even with different producers.
    """
    _check(type(base) is Pipeline and type(stage) is str)
    _check(type(pairs) is tuple and 1 <= len(pairs) <= 32)
    _check(
        all(
            type(p) is tuple and len(p) == 2 and all(type(x) is Pipeline for x in p)
            for p in pairs
        )
    )
    cells = (base, *(trial for pair in pairs for trial in pair))
    order = tuple(s.name for s in base.stages)
    _check(stage in order and len({c.name for c in cells}) == len(cells))
    _check(all(tuple(s.name for s in c.stages) == order for c in cells))
    books = {}

    def first(programs):
        return representatives(programs[1:], controls=programs[:1])

    for j, key in enumerate(order):
        programs = tuple(
            Program(c.name, c.stages[j].body, c.stages[j].contract) for c in cells
        )
        _check(all(p.contract == programs[0].contract for p in programs))
        books[key] = first(programs)
    # The per-stage ledger already requires byte equality, even for
    # a matching digest. Bind its exact equivalence classes in order.
    chain = first(
        tuple(
            Program(
                c.name,
                encode([books[k][c.name] for k in order]),
                encode(
                    [(k, sha(p.contract)) for k, p in zip(order, c.stages, strict=True)]
                ),
            )
            for c in cells
        )
    )
    scope = books[stage]
    result = []
    missing = {}
    for control, treatment in pairs:
        left, right = control.name, treatment.name
        altered = [name for name in order if books[name][left] != books[name][right]]
        problems = []
        if scope[left] == base.name:
            problems.append("probe_same_as_original")
        if scope[right] == base.name:
            problems.append("treatment_same_as_original")
        if stage not in altered:
            problems.append("no_target_contrast")
        if any(s != stage for s in altered):
            problems.append("other_stage_changed")
        if problems:
            missing[left] = problems
        result.append(
            {
                "control": left,
                "treatment": right,
                "differences": altered,
                "isolated_binary_contrast": not problems,
            }
        )
    levels = [len({scope[p[j].name] for p in pairs}) for j in (0, 1)]
    return {
        "target": stage,
        "stages": books,
        "whole": chain,
        "pairs": result,
        "unique_levels": levels,
        "issues": missing,
        "unique_programs": len(set(scope.values())),
        "complete_binary_contrast": not missing
        and len(set(scope.values())) == len(cells),
        "verified_execution": False,
        "measured_speedup": None,
        "promote": False,
    }
