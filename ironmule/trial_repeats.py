"""Replay complete replicated pairs without treating repeats as new baselines.

Each purchase includes all repeats, both orders and each enclosing cost.
The experimenter's independent receipt checks precede this in-memory step.
There is no service gate or device execution in this module.
"""

from dataclasses import dataclass
from fractions import Fraction
from statistics import median

from . import trial_curve as curve
from ._experience_store import encode, sha
from .trial_evidence import Pair
from .trial_history import Conditions, History, digest, integer, require
from .trial_policy import Trial


@dataclass(frozen=True)
class Repeats:
    program: str
    witness: str
    executed: bool
    pairs: tuple[Pair, ...]

    def __post_init__(self):
        require(
            digest(self.program)
            and digest(self.witness)
            and type(self.executed) is bool
            and type(self.pairs) is tuple
            and len(self.pairs) == 3
            and all(
                type(p) is Pair
                and p.reference == self.pairs[0].reference != self.program
                for p in self.pairs
            )
            and integer(self.cost, 1, 2**63 - 1)
        )

    @property
    def cost(self):
        return sum(sum(p.charged_ns) for p in self.pairs)

    def label(self):
        """One outcome for three repetitions. Never discard an unfavorable ordering."""
        ratios = [p.savings() for p in self.pairs]
        spreads = []
        for p in self.pairs:
            a, _, aa, _, x, xx = p.operator_ns
            spreads.append(
                (Fraction(abs(a - aa), min(a, aa)), Fraction(abs(x - xx), min(x, xx)))
            )
        values = [x for pair in ratios for x in pair]
        central = median(values)
        worst = min(values)
        above = all(
            median(x[j] for x in ratios) > median(x[j] for x in spreads)
            for j in range(2)
        )
        return Trial(
            float(central),
            float(worst),
            self.executed and worst > 0 and central >= Fraction(1, 25) and above,
            self.cost,
        )


@dataclass(frozen=True)
class Panel:
    task: Conditions
    responses: tuple[Repeats, ...]

    def __post_init__(self):
        require(
            type(self.task) is Conditions
            and len(self.task.load) == 4
            and self.task.load[0] == 1
            and self.task.unit_ns * curve.CAP < 2**63
            and type(self.responses) is tuple
            and len(self.responses) == 8
            and all(type(r) is Repeats for r in self.responses)
            and len(set(self.programs)) == 8
            and len({r.witness for r in self.responses}) == 8
            and len({r.pairs[0].reference for r in self.responses}) == 1
        )

    @property
    def programs(self):
        return tuple(v.program for v in self.responses)

    @property
    def control(self):
        return self.responses[0].pairs[0].reference


def _validate(panels):
    require(
        type(panels) is tuple
        and 4 <= len(panels) <= 64
        and all(type(p) is Panel for p in panels)
    )
    require(
        len({p.task.sample for p in panels}) == len(panels)
        and len({p.control for p in panels}) == len({p.programs for p in panels}) == 1
        and len({r.witness for p in panels for r in p.responses}) == 8 * len(panels)
    )


def history(training, *, hardware, design):
    _validate(training)
    require(digest(hardware) and digest(design))
    # Bind the controller to the physical program order as well as the
    # caller's protocol, including when permuted programs have equal labels.
    bound = sha(
        encode(
            {
                "schema": "replicates/1",
                "design": design,
                "programs": training[0].programs,
                "control": training[0].control,
            }
        )
    )
    return History(
        hardware,
        bound,
        tuple((p.task, tuple(v.label() for v in p.responses)) for p in training),
    )


def assess(training, validation, *, hardware, design, plan, expected):
    """Cold, two halves, full, a fixed choice and equal-limit search baselines."""
    _validate(training)
    _validate(validation)
    require(len(training) + len(validation) <= 64)
    _validate(training + validation)
    bank = history(training, hardware=hardware, design=design)
    require(digest(expected) and type(plan) is dict and sha(encode(plan)) == expected)
    targets = tuple(p.task for p in validation)
    require(encode(plan) == encode(curve.freeze(bank, targets)))
    fits, _ = curve._fit(bank)
    paths = {k: [] for k in curve.METHODS}
    traces = []
    by_task = []
    for panel, commit in zip(validation, plan["validation"], strict=True):
        response = curve._run(bank, fits, panel, commit)
        task = {k: curve.replay._statistics(rows) for k, rows in response.items()}
        for name, rows in response.items():
            paths[name].extend(rows)
        by_task.append(task)
        traces.append(
            {
                "sample": panel.task.sample,
                "group": panel.task.group,
                "statistics": task,
                "paths": {k: r[0] for k, r in response.items() if k != "random"},
                "random_digest": sha(encode(response["random"])),
            }
        )
    pooled = curve._contrast(by_task)
    omissions = {
        group: curve._contrast(
            [v for t, v in zip(targets, by_task, strict=True) if t.group != group]
        )
        for group in sorted({t.group for t in targets})
    }
    scores = curve._panel_errors(plan, validation)
    calibrated = all(
        scores["full"]["brier"] < scores[k]["brier"]
        and scores["full"]["mae"] <= scores[k]["mae"]
        for k in curve.SIZES[:-1]
    )
    robust = all(
        v["ahead"]
        for evaluation in (pooled, *omissions.values())
        for v in evaluation.values()
    )
    results = {}
    for name, rows in paths.items():
        stats = curve.replay._statistics(rows)
        size = (
            name
            if name in curve.SIZES
            else "cold"
            if name in ("grid", "random", "coordinate")
            else "full"
        )
        prior = plan["training"][size]["acquisition_ns"]
        expected_hits = len(targets) * stats["hit_rate"]
        total = prior + len(targets) * stats["spent_ns"]
        results[name] = {
            **stats,
            "history_ns": prior,
            "history_plus_search_ns": total,
            "including_history_per_hit_ns": total / expected_hits
            if expected_hits
            else None,
        }
    return {
        "schema": "replicated-operator-replay/1",
        "tasks": len(validation),
        "history": sha(bank.dump()),
        "training": plan["training"],
        "limit": curve.CAP,
        "methods": results,
        "errors": scores,
        "contrast": pooled,
        "without_group": omissions,
        "robust": robust,
        "calibrated": calibrated,
        "research_advantage": calibrated and robust,
        "hardware_transfer": False,
        "activation_allowed": False,
        "g2": False,
        "traces_sha256": sha(encode(traces)),
    }, traces
