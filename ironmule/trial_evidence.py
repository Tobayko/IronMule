"""Data-only replay of matched CPU operator experiments.

A measured operator response buys A/B/AA and B/A/AA against each
registered reference. Measurement integrity and execution identity must
be checked upstream. Reading a file here can never establish those facts
or qualify a product change. No paths, prompts, model weights or code
appear in this format.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from fractions import Fraction

from ._experience_store import encode, sha
from .trial_history import Conditions, History, digest, integer, require
from .trial_policy import Trial

LIMIT = 4 << 20
FORMAT = "isolated-cpu-pairs-v1"
ORDERS = ("A_B_AA", "B_A_AA")


def _hashes(items, lo, hi):
    require(
        type(items) is tuple
        and lo <= len(items) <= hi
        and all(digest(x) for x in items)
        and len(items) == len(set(items))
    )


@dataclass(frozen=True)
class Pair:
    """Physical order of six operator durations and their enclosing charges."""

    reference: str
    operator_ns: tuple[int, ...]
    charged_ns: tuple[int, ...]

    def __post_init__(self):
        require(digest(self.reference))
        for series in (self.operator_ns, self.charged_ns):
            require(
                type(series) is tuple
                and len(series) == 6
                and all(integer(v, 1, 2**63 - 1) for v in series)
            )
        require(
            all(a <= b for a, b in zip(self.operator_ns, self.charged_ns, strict=True))
        )

    def savings(self):
        a, b, aa, y, x, xx = self.operator_ns
        return (1 - Fraction(b, min(a, aa)), 1 - Fraction(y, min(x, xx)))


@dataclass(frozen=True)
class Response:
    """A completed measurement including controls and numerical witness digest."""

    program: str
    witness: str
    pairs: tuple[Pair, ...]

    def __post_init__(self):
        require(digest(self.program) and digest(self.witness))
        require(type(self.pairs) is tuple and all(type(x) is Pair for x in self.pairs))
        _hashes(tuple(x.reference for x in self.pairs), 1, 4)
        require(self.program not in (p.reference for p in self.pairs))
        require(integer(self.cost, 1, 2**63 - 1))

    @property
    def cost(self):
        return sum(sum(x.charged_ns) for x in self.pairs)

    def label(self):
        """Keep negative effects even where any single direction vetoes."""
        exact = [p.savings() for p in self.pairs]
        # Match the original floating point report and require the exact
        # inequalities too. A rounding tie must never qualify a candidate.
        measured = [[1 - float(1 - v) for v in row] for row in exact]
        saving = min(sum(row) / 2 for row in measured)
        worst = min(map(min, measured))
        passed = (
            worst > 0
            and saving >= 0.04
            and min(map(min, exact)) > 0
            and min(sum(row) / 2 for row in exact) >= Fraction(1, 25)
        )
        return Trial(saving, worst, passed, self.cost)


@dataclass(frozen=True)
class Panel:
    task: Conditions
    responses: tuple[Response, ...]

    def __post_init__(self):
        require(
            type(self.task) is Conditions
            and self.task.unit_ns <= (2**63 - 1) // 3
            and type(self.responses) is tuple
            and all(type(v) is Response for v in self.responses)
        )
        _hashes(self.programs, 2, 8)
        _hashes(
            tuple(x.witness for x in self.responses),
            len(self.programs),
            len(self.programs),
        )
        require(
            all(
                tuple(p.reference for p in r.pairs) == self.controls
                for r in self.responses
            )
        )

    @property
    def programs(self):
        return tuple(v.program for v in self.responses)

    @property
    def controls(self):
        return tuple(p.reference for p in self.responses[0].pairs)

    @classmethod
    def parse(cls, raw):
        task = raw["task"]
        rows = raw["responses"]
        require(type(task) is dict and type(rows) is list and 2 <= len(rows) <= 8)
        answers = []
        for x in rows:
            require(
                type(x) is dict
                and type(x["pairs"]) is list
                and 1 <= len(x["pairs"]) <= 4
            )
            pairs = tuple(
                Pair(p["reference"], tuple(p["operator_ns"]), tuple(p["charged_ns"]))
                for p in x["pairs"]
            )
            answers.append(Response(x["program"], x["witness"], pairs))
        return cls(
            Conditions(
                task["sample"], task["group"], tuple(task["load"]), task["unit_ns"]
            ),
            tuple(answers),
        )


@dataclass(frozen=True)
class Study:
    hardware: str
    design: str
    model: str
    parent: str
    protocol: str
    training: tuple[Panel, ...]
    validation: tuple[Panel, ...]

    def __post_init__(self):
        require(
            all(
                digest(x)
                for x in (
                    self.hardware,
                    self.design,
                    self.model,
                    self.parent,
                    self.protocol,
                )
            )
        )
        for phase in (self.training, self.validation):
            require(
                type(phase) is tuple
                and 2 <= len(phase) <= 64
                and all(type(x) is Panel for x in phase)
            )
        tasks = self.training + self.validation
        require(
            not {p.task.group for p in self.training}.intersection(
                p.task.group for p in self.validation
            )
        )
        require(len({x.task.sample for x in tasks}) == len(tasks))
        require(len({len(x.task.load) for x in tasks}) == 1)
        require(all(p.programs == tasks[0].programs for p in tasks))
        require(
            len({r.witness for x in tasks for r in x.responses})
            == len(tasks) * len(tasks[0].programs)
        )
        require(
            not set(tasks[0].programs).intersection(
                r for x in tasks for r in x.controls
            )
        )

    def history(self):
        return History(
            self.hardware,
            self.design,
            tuple(
                (x.task, tuple(r.label() for r in x.responses)) for x in self.training
            ),
        )

    def dump(self):
        data = encode({"format": FORMAT, "orders": ORDERS, **asdict(self)}) + b"\n"
        require(len(data) <= LIMIT)
        return data

    @classmethod
    def restore(cls, data, expected):
        require(
            type(data) is bytes
            and 0 < len(data) <= LIMIT
            and digest(expected)
            and sha(data) == expected
        )
        try:
            raw = json.loads(data)
            require(
                type(raw) is dict
                and raw["format"] == FORMAT
                and raw["orders"] == list(ORDERS)
            )
            for key in ("training", "validation"):
                require(type(raw[key]) is list and 2 <= len(raw[key]) <= 64)
            obj = cls(
                raw["hardware"],
                raw["design"],
                raw["model"],
                raw["parent"],
                raw["protocol"],
                *(
                    tuple(Panel.parse(p) for p in raw[k])
                    for k in ("training", "validation")
                ),
            )
            require(obj.dump() == data)
            return obj
        except (ValueError, TypeError, OverflowError, KeyError, RecursionError) as exc:
            raise ValueError("invalid isolated CPU replay") from exc
