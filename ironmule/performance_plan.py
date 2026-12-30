"""Finite, budget-aware research priorities. No worker, network or write API.

Rank conditional whole-path hypotheses, not isolated speedups. Measured local
effects and roofline scenarios are separate inputs. No apparent capacity or
available computing credit in this model can authorize an experiment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from math import log2

from . import critical_path as cp
from . import performance_limits as evidence
from . import resource_roofline as roof
from ._experience_store import encode, sha

TACTICS = (
    "scheduling",
    "reuse",
    "layout",
    "cpp",
    "simd",
    "cuda",
    "fusion",
    "overlap",
    "algorithm",
    "measure",
)
RISKS = {
    "scheduling": ("tail_latency", "starvation", "throughput"),
    "reuse": ("footprint", "stale_state", "isolation"),
    "layout": ("repacking", "fragmentation", "cache_pressure"),
    "cpp": ("interop", "allocation", "race"),
    "simd": ("alignment", "numerics", "portability"),
    "cuda": ("occupancy", "numerics", "launches"),
    "fusion": ("registers", "numerics", "synchronization"),
    "overlap": ("dependencies", "queueing", "memory"),
    "algorithm": ("accuracy", "extra_state", "unseen_shapes"),
    "measure": ("instrumentation", "clock_alignment"),
}


def _check(rule):
    if not rule:
        raise ValueError("invalid performance research plan")


@dataclass(frozen=True, slots=True)
class Resources:
    """Upper prices. Occupancy of a paid worker includes setup and shutdown."""

    development_ms: int
    test_ms: int
    gpu_ms: int
    charge_micro_usd: int | None

    def __post_init__(self):
        _check(
            all(roof._nat(x) for x in (self.development_ms, self.test_ms, self.gpu_ms))
        )
        _check(self.charge_micro_usd is None or roof._nat(self.charge_micro_usd))
        _check(self.gpu_ms or self.charge_micro_usd in (None, 0))

    def share(self, allowance):
        # Spending uncertainty denies paid work while leaving free CPU
        # analysis possible. Do not mix money and time by adding raw units.
        _check(type(allowance) is Resources)
        ratios = []
        for k, v in asdict(self).items():
            lim = getattr(allowance, k)
            if v is None or (v and (lim is None or v > lim)):
                return None
            if v:
                ratios.append(v / lim)
        return max(ratios, default=0.0)


@dataclass(frozen=True, slots=True)
class WorkChange:
    """Use matched rates and the same output obligation for both algorithms."""

    before: roof.Demand
    after: roof.Demand

    def __post_init__(self):
        a, b = self.before, self.after
        _check(
            type(a) is type(b) is roof.Demand
            and a.algorithm != b.algorithm
            and a.outputs is not None
            and (a.scope, a.basis, a.arithmetic, a.outputs)
            == (b.scope, b.basis, b.arithmetic, b.outputs)
        )
        _check(
            all(
                (getattr(a, k) is None) == (getattr(b, k) is None)
                for k in (*roof.CHANNELS, "serial_ns")
            )
        )

    def changes(self):
        return {
            k: getattr(self.after, k) - getattr(self.before, k)
            for k in (*roof.CHANNELS, "serial_ns")
            if getattr(self.before, k) is not None
        }

    def lines(self, context, rates):
        _check(
            (context.scope, context.algorithm)
            == (self.before.scope, self.before.algorithm)
        )
        a, b = (
            roof.assess(w, rates, device=context.device)
            for w in (self.before, self.after)
        )
        return {k: roof.compare(a, b, kind=k) for k in roof.KINDS}


@dataclass(frozen=True, slots=True)
class Arm:
    source: str
    family: str
    tactic: str
    resources: Resources
    overhead_ns: int = 0
    experiment: evidence.Contrast | None = None
    work: WorkChange | None = None

    def __post_init__(self):
        _check(
            roof._key(self.source)
            and roof._text(self.family)
            and self.tactic in TACTICS
            and type(self.resources) is Resources
            and self.resources.test_ms > 0
            and roof._nat(self.overhead_ns)
        )
        if self.experiment is not None:
            _check(
                type(self.experiment) is evidence.Contrast
                and self.experiment.candidate == self.source
            )
        if self.work is not None:
            _check(
                type(self.work) is WorkChange
                and self.work.after.algorithm == self.source
            )
        if self.tactic == "algorithm":
            _check(
                self.work is not None
                and any(v < 0 for v in self.work.changes().values())
            )


@dataclass(frozen=True, slots=True)
class Record:
    """Research outcome already independently checked for this workload."""

    context: evidence.Context
    source: str
    trial: str
    tactic: str
    family: str
    success: bool
    forecast: float | None
    actual: float | None

    def __post_init__(self):
        _check(
            type(self.context) is evidence.Context
            and roof._key(self.source)
            and roof._key(self.trial)
            and self.tactic in TACTICS
            and roof._text(self.family)
            and type(self.success) is bool
        )
        _check(
            all(
                v is None or type(v) in (float, int) and -1e15 <= v <= 1
                for v in (self.forecast, self.actual)
            )
        )
        _check(not self.success or self.actual is not None and self.actual > 0)


def _entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p)


def _calibration(prior):
    n = len(prior)
    s = sum(r.success for r in prior)
    p = (s + 1) / (n + 2)
    information = (
        _entropy(p)
        - p * _entropy((s + 2) / (n + 3))
        - (1 - p) * _entropy((s + 1) / (n + 3))
    )
    errors = [
        r.actual - r.forecast
        for r in prior
        if r.actual is not None and r.forecast is not None
    ]
    correction = sum(max(-0.5, min(0.5, e)) for e in errors) / (len(errors) + 4)
    return {
        "studies": n,
        "passes": s,
        "probability": p,
        "information_bits": max(0.0, information),
        "residual_count": len(errors),
        "correction": correction,
        "error_scale": sum(map(abs, errors)) / len(errors) if errors else None,
    }


def _target(trace, item):
    # Recompute the dependency join after each intervention. An exposure-only
    # marker clock has no inferred cross-stream precedence.
    if type(trace) is cp.Timeline:
        op = trace.opportunity(item.family)
        return op["elimination"]["latency_gain"], trace.wall, "declared_dependencies"
    _check(type(trace) is Exposure and item.family in trace.times)
    return (
        trace.times[item.family] / trace.wall,
        trace.wall,
        "exclusive_marker_time_only",
    )


@dataclass(frozen=True, slots=True)
class Exposure:
    """Matched marker union. Exclude all shared time from the ranking."""

    wall: int
    rows: tuple[tuple[str, int], ...]
    source: str

    def __post_init__(self):
        _check(
            roof._nat(self.wall, 1)
            and roof._key(self.source)
            and type(self.rows) is tuple
            and 0 < len(self.rows) <= 256
        )
        _check(
            all(
                type(row) is tuple
                and len(row) == 2
                and roof._text(row[0])
                and roof._nat(row[1])
                for row in self.rows
            )
        )
        _check(
            len(self.times) == len(self.rows) and sum(self.times.values()) <= self.wall
        )

    @property
    def times(self):
        return dict(self.rows)


def _row(context, trace, item, past, allowance, rates):
    best, wall, level = _target(trace, item)
    share = item.resources.share(allowance)
    fit = _calibration(
        [p for p in past if (p.tactic, p.family) == (item.tactic, item.family)]
    )
    gain = None
    scenario = None
    saved = None
    if item.work:
        scenario = item.work.lines(context, rates)
    if item.experiment:
        x = item.experiment
        _check(x.context == context and x.source not in {p.trial for p in past})
        if x.valid:
            # Apply the worst matched ratio, not the fastest local event.
            ratio = max(
                Fraction(b + x.error_ns, min(a, aa) - x.error_ns)
                for a, b, aa in x.elapsed
            )
            _check(0 < ratio <= 1024)
            if ratio.denominator > 10**12:
                # Round UP, so a long timed region cannot invent a saving.
                ratio = Fraction(
                    -(-(ratio.numerator * 10**12) // ratio.denominator), 10**12
                )
            if type(trace) is cp.Timeline:
                saved = trace.project(
                    {item.family: ratio}, overhead_ns=item.overhead_ns
                )["latency_gain"]
                gain = min(best - item.overhead_ns / wall, saved + fit["correction"])
            else:
                saved = best * float(1 - ratio) - item.overhead_ns / wall
    potential = max(0.0, best - item.overhead_ns / wall)
    # Information has explicit headroom weighting. A cold trial with unknown
    # time can have research value without a positive speed prediction.
    value = 0.0 if gain is None else gain * fit["probability"]
    info = potential * fit["information_bits"]
    blocked = None
    if share is None:
        blocked = "price_unknown_or_exceeds_budget"
    elif item.experiment and not item.experiment.valid:
        blocked = "invalid_probe"
    elif (gain is not None and gain <= 0) or (saved is not None and saved <= 0):
        blocked = "no_expected_gain"
    elif potential <= 0:
        blocked = "off_path"
    score = (value + info) / max(1e-12, share) if not blocked else 0.0
    return {
        "source": item.source,
        "family": item.family,
        "tactic": item.tactic,
        "basis": level,
        "limit_share": best,
        "potential": potential,
        "conditional_saving": saved,
        "estimated_end_to_end_saving": gain,
        "cost_upper": asdict(item.resources),
        "cost_fraction": share,
        "calibration": fit,
        "possible_side_effects": list(RISKS[item.tactic]),
        "work_change": item.work.changes() if item.work else None,
        "envelopes": scenario,
        "value": value,
        "information_value": info,
        "score": score,
        "blocked": blocked,
    }


def prioritize(
    context,
    trace,
    arms,
    history,
    allowance,
    *,
    remaining,
    plateau=False,
    exploration_left=1,
    rates=(),
):
    """Rank an immutable finite menu. Call again only after a new observation."""
    _check(
        type(context) is evidence.Context
        and type(allowance) is Resources
        and type(arms) is tuple
        and len(arms) <= 512
        and all(type(a) is Arm and a.source != context.algorithm for a in arms)
        and len({a.source for a in arms}) == len(arms)
    )
    _check(
        type(history) is tuple
        and len(history) <= 4096
        and all(type(r) is Record and r.context == context for r in history)
        and len({p.trial for p in history})
        == len(history)
        == len({p.source for p in history})
    )
    _check(
        roof._nat(remaining, 0, 4096)
        and type(plateau) is bool
        and roof._nat(exploration_left, 0, 256)
    )
    _check(
        type(trace) in (cp.Timeline, Exposure)
        and type(rates) is tuple
        and all(type(r) is roof.Rate and r.device == context.device for r in rates)
    )
    clock = (
        asdict(trace)
        if type(trace) is Exposure
        else [
            trace.wall,
            [(k, asdict(span), trace.deps[k]) for k, span in trace.nodes.items()],
        ]
    )
    seen = {x.source for x in history}
    rows = []
    for arm in arms:
        if arm.source in seen:
            continue
        row = _row(context, trace, arm, history, allowance, rates)
        if plateau and not row["blocked"]:
            if arm.tactic not in ("algorithm", "measure"):
                row["blocked"] = "need_different_mechanism"
            elif not exploration_left:
                row["blocked"] = "exploration_spent"
            elif row["calibration"]["information_bits"] < 0.01 and row["value"] <= 0:
                row["blocked"] = "little_information"
        rows.append(row)
    choices = sorted(
        (r for r in rows if not r["blocked"] and r["score"] > 0),
        key=lambda r: (-r["score"], r["source"]),
    )
    stop = (
        "trial_limit"
        if not remaining
        else "menu_exhausted"
        if not rows
        else "no_supported_experiment"
        if not choices
        else None
    )
    return {
        "schema": "ironmule.hardware-plan/1",
        "context": asdict(context),
        "clock_sha256": sha(encode(clock)),
        "prices_and_interventions": sha(encode([asdict(a) for a in arms])),
        "rates": sha(encode([asdict(r) for r in rates])),
        "history": sha(encode([asdict(r) for r in history])),
        "budget": asdict(allowance),
        "remaining": remaining,
        "plateau": plateau,
        "exploration_left": exploration_left,
        "menu": rows,
        "ranking": [r["source"] for r in choices],
        "next": None if stop else choices[0]["source"],
        "pause": stop,
        "hardware_maximum": False,
        "permission": False,
    }
