"""Resource-specific ceilings for a single algorithm, device and workload.

Costs are amounts, rates are units per second, times are nanoseconds. Overlapping
constraints combine by maximum. Physical byte counters, logical bytes and warp
sector requests are different units and must never be substituted for one another.
"""

from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import median

from ._experience_store import DIGEST, encode, sha

CHANNELS = ("compute", "dram", "cache", "link")
KINDS = ("nominal", "measured")
BASES = ("counter", "lower_bound", "conditional", "proxy")
NS = 1_000_000_000


def _require(rule):
    if not rule:
        raise ValueError("invalid performance envelope")


def _nat(v, lo=0, hi=2**63 - 1):
    return type(v) is int and lo <= v <= hi


def _key(v):
    return type(v) is str and DIGEST.fullmatch(v) is not None


def _text(v):
    return (
        type(v) is str
        and v.isascii()
        and v.isprintable()
        and v == v.strip()
        and 0 < len(v) <= 96
    )


@dataclass(frozen=True, slots=True)
class Demand:
    """One homogeneous phase. Explicit zero and unavailable are different."""

    scope: str
    algorithm: str
    basis: str
    arithmetic: str
    compute: int | None
    dram: int | None
    cache: int | None
    link: int | None
    serial_ns: int | None
    outputs: int | None = None

    def __post_init__(self):
        _require(
            _key(self.scope)
            and _key(self.algorithm)
            and _text(self.basis)
            and self.basis in BASES
            and _text(self.arithmetic)
        )
        _require(
            all(
                v is None or _nat(v)
                for v in (
                    self.compute,
                    self.dram,
                    self.cache,
                    self.link,
                    self.serial_ns,
                )
            )
        )
        _require(self.outputs is None or _nat(self.outputs, 1))
        _require(
            self.basis != "proxy" or (self.dram is self.cache is self.link is None)
        )

    def unit(self, name):
        return self.arithmetic if name == "compute" else "bytes"


@dataclass(frozen=True, slots=True)
class Rate:
    """One upper specification or independently calibrated sustainable rate."""

    device: str
    channel: str
    unit: str
    kind: str
    per_s: int
    source: str
    samples: int = 0
    low: int | None = None
    high: int | None = None

    def __post_init__(self):
        _require(
            _key(self.device)
            and _key(self.source)
            and _text(self.channel)
            and self.channel in CHANNELS
        )
        _require(
            _text(self.kind)
            and self.kind in KINDS
            and _text(self.unit)
            and _nat(self.per_s, 1)
            and _nat(self.samples, 0, 4096)
        )
        _require((self.unit != "bytes") == (self.channel == "compute"))
        if self.kind == "nominal":
            _require(self.samples == 0 and self.low is self.high is None)
        else:
            _require(
                self.samples >= 3
                and _nat(self.low, 1)
                and _nat(self.high, 1)
                and self.low <= self.per_s <= self.high
            )


@dataclass(frozen=True, slots=True)
class Sample:
    run: str
    device: str
    protocol: str
    channel: str
    unit: str
    amount: int
    duration_ns: int
    at_ns: int

    def __post_init__(self):
        _require(
            all(_key(k) for k in (self.run, self.device, self.protocol))
            and _text(self.channel)
            and self.channel in CHANNELS
        )
        _require(
            _text(self.unit) and (self.unit != "bytes") == (self.channel == "compute")
        )
        _require(all(_nat(v, 1) for v in (self.amount, self.duration_ns, self.at_ns)))


def calibrate(samples, *, device, protocol, now_ns, max_age_ns):
    """Same protocol and device only. Never fit a peak from the target run."""
    _require(
        _key(device)
        and _key(protocol)
        and _nat(now_ns, 1)
        and _nat(max_age_ns, 1)
        and type(samples) is tuple
        and 3 <= len(samples) <= 4096
        and all(type(x) is Sample for x in samples)
    )
    rows = sorted(samples, key=lambda x: (x.at_ns, x.run))
    first = rows[0]
    _require(
        len({u.run for u in rows}) == len(rows)
        and all(
            u.protocol == protocol
            and u.device == device
            and u.channel == first.channel
            and u.unit == first.unit
            and 0 < now_ns - u.at_ns <= max_age_ns
            for u in rows
        )
    )
    values = [Fraction(x.amount * NS, x.duration_ns) for x in rows]
    return Rate(
        device,
        first.channel,
        first.unit,
        "measured",
        int(median(values)),
        sha(encode([asdict(x) for x in rows])),
        len(rows),
        int(min(values)),
        int(max(values)),
    )


def _ceil(n):
    return -(-n.numerator // n.denominator)


def _line(work, kind, rates, elapsed_ns):
    limits = {}
    missing = []
    channels = {}
    for key in CHANNELS:
        amount = getattr(work, key)
        r = rates.get((key, kind))
        if amount is None:
            missing.append(key + "_amount")
        elif amount and r is None:
            missing.append(key + "_rate")
        elif amount:
            limits[key] = Fraction(amount * NS, r.per_s)
            channels[key] = {
                "amount": amount,
                "rate_per_s": r.per_s,
                "source": r.source,
                "floor_ns": _ceil(limits[key]),
                "observed_per_s": amount * NS / elapsed_ns if elapsed_ns else None,
                "rate_ratio": float(limits[key] / elapsed_ns) if elapsed_ns else None,
                "observed_range_per_s": [r.low, r.high] if r.samples else None,
                "samples": r.samples,
            }
    if work.serial_ns is None:
        missing.append("serial_ns")
    elif work.serial_ns:
        limits["dependencies"] = Fraction(work.serial_ns)
    maximum = max(limits.values(), default=None)
    leaders = [k for k, v in limits.items() if v == maximum]
    ratio = float(maximum / elapsed_ns) if elapsed_ns and maximum else None
    exceeds = sorted(k for k, v in limits.items() if elapsed_ns and v > elapsed_ns)
    consistent = not exceeds
    complete = bool(maximum) and not missing
    status = (
        "inconsistent"
        if not consistent
        else "unavailable"
        if not limits
        else "partial"
        if missing
        else "complete"
    )
    usable = consistent and complete and work.basis in ("counter", "lower_bound")
    return {
        "status": status,
        "kind": kind,
        "missing": missing,
        "limiting": leaders,
        "limits": channels,
        "parallel_floor_ns": work.serial_ns,
        "estimated_floor_ns": _ceil(maximum) if maximum else None,
        "basis": work.basis,
        "ratio_to_observation": ratio,
        "exceeds": exceeds,
        "practical_efficiency": ratio
        if usable and kind == "measured" and work.basis == "counter"
        else None,
        "conditional_units_per_s": float(work.outputs * NS / maximum)
        if work.outputs and maximum and consistent
        else None,
        "evidence_for_proximity": bool(
            usable and elapsed_ns and kind == "nominal" and work.basis == "lower_bound"
        ),
        # No history or single model establishes a universal physical maximum.
        "hardware_maximum": False,
    }


def assess(work, rates, *, device, elapsed_ns=None):
    """Re-evaluate after a work change. A missing channel never becomes zero."""
    _require(
        type(work) is Demand
        and _key(device)
        and type(rates) is tuple
        and len(rates) <= 8
    )
    _require(elapsed_ns is None or _nat(elapsed_ns, 1))
    inputs = {}
    for r in rates:
        _require(
            type(r) is Rate
            and r.device == device
            and r.unit == work.unit(r.channel)
            and (r.channel, r.kind) not in inputs
        )
        inputs[r.channel, r.kind] = r
    for channel in CHANNELS:
        peak = inputs.get((channel, "nominal"))
        effective = inputs.get((channel, "measured"))
        _require(not (peak and effective and effective.per_s > peak.per_s))
    result = {k: _line(work, k, inputs, elapsed_ns) for k in KINDS}
    return {
        "schema": "ironmule.roofline/1",
        "scope": work.scope,
        "algorithm": work.algorithm,
        "device": device,
        "demand": asdict(work),
        "elapsed_ns": elapsed_ns,
        "arithmetic_intensity": work.compute / work.dram
        if work.dram and work.compute is not None
        else None,
        "lines": result,
        "approved": False,
        "measured_gain": None,
    }


def compare(old, new, *, kind):
    """Fixed-workload ideal shift, never a measured speedup."""
    _require(
        kind in KINDS
        and old["scope"] == new["scope"]
        and old["device"] == new["device"]
        and old["demand"]["outputs"] == new["demand"]["outputs"]
        and old["demand"]["basis"] == new["demand"]["basis"]
    )
    a, b = old["lines"][kind], new["lines"][kind]
    _require(
        all(
            a["limits"][k]["source"] == b["limits"][k]["source"]
            and a["limits"][k]["rate_per_s"] == b["limits"][k]["rate_per_s"]
            for k in a["limits"].keys() & b["limits"].keys()
        )
    )
    first, last = a["estimated_floor_ns"], b["estimated_floor_ns"]
    return {
        "before": a["limiting"],
        "after": b["limiting"],
        "changed_algorithm": old["algorithm"] != new["algorithm"],
        "conditional_speedup": first / last
        if a["status"] == b["status"] == "complete"
        else None,
        "measured_gain": None,
        "approved": False,
    }
