"""Evidence levels for *conditional* algorithm and resource limits.

A slow component, an occupied resource, an attainable intervention and a
proven lower bound are different facts. This module cannot authorize a trial.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction

from . import resource_roofline as roof
from ._experience_store import encode, sha

CHANNELS = roof.CHANNELS
LIMITS = (
    "large_observed_opportunity",
    "diminishing_returns",
    "search_exhausted",
    "insufficient_evidence",
    "near_conditional_limit",
)
MIN_REPEATS = 3
NEAR = Fraction(95, 100)
LARGE = Fraction(1, 10)
SMALL = Fraction(1, 100)


def _check(rule):
    if not rule:
        raise ValueError("unverified conditional performance limit")


@dataclass(frozen=True, slots=True)
class Context:
    """Scope binds model, workload, protocol and concurrency independently of the algorithm."""

    device: str
    scope: str
    algorithm: str
    protocol: str

    def __post_init__(self):
        _check(
            all(
                roof._key(v)
                for v in (self.device, self.scope, self.algorithm, self.protocol)
            )
        )


@dataclass(frozen=True, slots=True)
class Repeat:
    context: Context
    run: str
    at_ns: int
    elapsed_ns: int
    uncertainty_ns: int
    measured: roof.Demand

    def __post_init__(self):
        d = self.measured
        _check(
            type(self.context) is Context
            and roof._key(self.run)
            and roof._nat(self.at_ns, 1)
            and roof._nat(self.elapsed_ns, 1)
            and roof._nat(self.uncertainty_ns, 0, self.elapsed_ns - 1)
            and type(d) is roof.Demand
            and d.basis == "counter"
            and (d.scope, d.algorithm) == (self.context.scope, self.context.algorithm)
        )


@dataclass(frozen=True, slots=True)
class Contrast:
    """One intervention, two control comparisons in each of two orders.

    Durations refer to the same objective and scope. No direction is inferred
    from a pass bit. 'valid' requires a verified executable and correct output.
    """

    context: Context
    candidate: str
    source: str
    attempt: int
    elapsed: tuple[tuple[int, int, int], tuple[int, int, int]]
    error_ns: int
    valid: bool

    def __post_init__(self):
        _check(
            type(self.context) is Context
            and roof._key(self.candidate)
            and roof._key(self.source)
            and self.candidate != self.context.algorithm
            and roof._nat(self.attempt, 1)
            and roof._nat(self.error_ns)
            and type(self.valid) is bool
            and type(self.elapsed) is tuple
            and len(self.elapsed) == 2
        )
        for t in self.elapsed:
            _check(
                type(t) is tuple
                and len(t) == 3
                and all(roof._nat(x, self.error_ns + 1) for x in t)
            )

    def conservative(self):
        # Independent bounded timer error on the two clocks.
        return min(
            1 - Fraction(b + self.error_ns, min(a, aa) - self.error_ns)
            for a, b, aa in self.elapsed
        )


@dataclass(frozen=True, slots=True)
class Screened:
    """A consumed hypothesis without a timing, never a zero-gain measurement."""

    context: Context
    candidate: str
    source: str
    attempt: int
    reason: str

    def __post_init__(self):
        _check(
            type(self.context) is Context
            and roof._key(self.candidate)
            and self.candidate != self.context.algorithm
            and roof._key(self.source)
            and roof._nat(self.attempt, 1)
            and self.reason
            in (
                "technical_error",
                "structural_veto",
                "correctness_veto",
                "identity_veto",
                "insufficient_activity",
            )
        )


def _calibration(context, nominal, calibration, repeats, *, now_ns, max_age_ns):
    _check(
        type(nominal) is tuple
        and all(
            type(r) is roof.Rate and r.kind == "nominal" and r.device == context.device
            for r in nominal
        )
        and len({r.channel for r in nominal}) == len(nominal)
        and type(calibration) is tuple
        and len(calibration) <= 16384
        and all(type(r) is roof.Sample for r in calibration)
        and roof._nat(now_ns, 1)
        and roof._nat(max_age_ns, 1)
    )
    trials = set()
    for r in repeats:
        _check(
            type(r) is Repeat
            and r.context == context
            and r.run not in trials
            and 0 < now_ns - r.at_ns <= max_age_ns
        )
        trials.add(r.run)
    anchored = tuple(nominal)
    ignored = []
    for r in calibration:
        _check(
            r.run not in trials
            and r.device == context.device
            and r.protocol == context.protocol
            and 0 < now_ns - r.at_ns <= max_age_ns
        )
    for k in CHANNELS:
        group = tuple(r for r in calibration if r.channel == k)
        _check(
            len({r.run for r in group}) == len(group)
            and len({r.unit for r in group}) <= 1
        )
        if len(group) < MIN_REPEATS:
            if group:
                ignored.append(k)
            continue
        anchored += (
            roof.calibrate(
                group,
                device=context.device,
                protocol=context.protocol,
                now_ns=now_ns,
                max_age_ns=max_age_ns,
            ),
        )
    return anchored, ignored


def _near(context, floor, rates, repeats):
    signatures = []
    if floor is not None:
        _check(
            type(floor) is roof.Demand
            and floor.basis == "lower_bound"
            and (floor.scope, floor.algorithm) == (context.scope, context.algorithm)
        )
        # Also validate unit consistency when a campaign has not started yet.
        roof.assess(floor, rates, device=context.device)
    for trial in repeats:
        actual = trial.measured
        measured = roof.assess(
            actual, rates, device=context.device, elapsed_ns=trial.elapsed_ns
        )
        evidence = None
        if floor is not None:
            _check(
                floor.arithmetic == actual.arithmetic
                and floor.outputs == actual.outputs
            )
            for k in (*CHANNELS, "serial_ns"):
                low, high = getattr(floor, k), getattr(actual, k)
                if low is not None and high is not None:
                    _check(low <= high)
            evidence = roof.assess(
                floor,
                rates,
                device=context.device,
                elapsed_ns=trial.elapsed_ns + trial.uncertainty_ns,
            )
        line = evidence and evidence["lines"]["nominal"]
        ratio = None if not line else line["ratio_to_observation"]
        practical = measured["lines"]["measured"]
        sources = [
            r for r in rates if r.kind == "measured" and getattr(actual, r.channel)
        ]
        stable = bool(sources) and all(
            100 * (r.high - r.low) <= 5 * r.per_s for r in sources
        )
        # A local microbenchmark is not a physical peak. An inconsistent or
        # partial measurement prompts recalibration instead of clipping to 1.
        near = bool(
            line
            and line["evidence_for_proximity"]
            and line["limits"]
            and ratio >= float(NEAR)
            and measured["lines"]["nominal"]["status"] == "complete"
            and practical["status"] == "complete"
            and stable
            and actual.outputs is not None
        )
        signatures.append(
            {
                "run": trial.run,
                "elapsed_ns": trial.elapsed_ns,
                "error_ns": trial.uncertainty_ns,
                "ratio_low": ratio,
                "stable_calibration": stable,
                "measured": measured,
                "lower": evidence,
                "near": near,
            }
        )
    return signatures


def classify(
    context,
    *,
    proposed=(),
    contrasts=(),
    floor=None,
    nominal=(),
    calibration=(),
    repeats=(),
    now_ns,
    max_age_ns,
):
    """Distinguish exhaustion, decline, measured potential and proximity.

    Repeated failures alone can only exhaust an explicitly finite search menu.
    The limit assessment is recomputed for the current algorithm every time.
    """
    _check(
        type(context) is Context
        and type(proposed) is tuple
        and len(proposed) <= 4096
        and all(roof._key(k) and k != context.algorithm for k in proposed)
        and len(set(proposed)) == len(proposed)
        and type(contrasts) is tuple
        and len(contrasts) <= 4096
        and type(repeats) is tuple
        and len(repeats) <= 256
    )
    rates, ignored = _calibration(
        context, nominal, calibration, repeats, now_ns=now_ns, max_age_ns=max_age_ns
    )
    evidence = _near(context, floor, rates, repeats)
    runs = {r.run for r in repeats} | {s.run for s in calibration}
    seen = set()
    marks = []
    prev = 0
    for row in contrasts:
        _check(
            type(row) in (Contrast, Screened)
            and row.context == context
            and row.source not in runs
            and row.candidate not in seen
            and row.attempt > prev
        )
        runs.add(row.source)
        seen.add(row.candidate)
        prev = row.attempt
        marks.append(
            row.conservative() if type(row) is Contrast and row.valid else None
        )
    exhausted = bool(proposed) and set(proposed) <= seen
    diminishing = (
        len(marks) >= 3
        and None not in marks[-3:]
        and marks[-3] > marks[-2] > marks[-1] > 0
        and marks[-1] <= SMALL
    )
    opportunity = any(m is not None and m >= LARGE for m in marks)
    near = len(evidence) >= MIN_REPEATS and all(r["near"] for r in evidence)
    if near:
        state = "near_conditional_limit"
    elif diminishing:
        state = "diminishing_returns"
    elif opportunity:
        state = "large_observed_opportunity"
    elif exhausted:
        state = "search_exhausted"
    else:
        state = "insufficient_evidence"
    return {
        "schema": "ironmule.performance-limits/1",
        "context": asdict(context),
        "input": sha(
            encode(
                [
                    asdict(context),
                    proposed,
                    [asdict(c) for c in contrasts],
                    asdict(floor) if floor else None,
                    [asdict(r) for r in nominal],
                    [asdict(r) for r in calibration],
                    [asdict(r) for r in repeats],
                    now_ns,
                    max_age_ns,
                ]
            )
        ),
        "state": state,
        "observed_savings": [float(v) if v is not None else None for v in marks],
        "untimed": {r.candidate: r.reason for r in contrasts if type(r) is Screened},
        "untried": sorted(set(proposed) - seen),
        "exhausted": exhausted,
        "diminishing": diminishing,
        "opportunity": opportunity,
        "consider_new_algorithm": near or exhausted or diminishing,
        "scope_of_limit": "current_algorithm_and_assumptions" if near else None,
        "evidence": evidence,
        "short_calibrations": ignored,
        "hardware_maximum": False,
        "permission": False,
    }
