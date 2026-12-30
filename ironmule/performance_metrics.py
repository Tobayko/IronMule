"""Request-level objectives for Dream, never a release decision.

A wave is measured from a common epoch. Waves run serially, requests inside
each wave overlap. Only count a token towards goodput when its entire request
was correct and met BOTH service objectives. Failed rows still consume time.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from ._experience_store import encode, sha
from .resource_roofline import _key, _nat, _text

MAXIMUM = (
    "output_tps",
    "per_user_tps",
    "requests_per_s",
    "goodput_tps",
    "tokens_per_joule",
    "good_tokens_per_joule",
)
MINIMUM = (
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_max_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
    "peak_bytes",
    "usd_per_million",
    "usd_per_good_million",
)
BASIC = MAXIMUM[:4] + MINIMUM[:6]
ORDERS = ("A,B,AA", "B,A,AA")


def _check(rule):
    if not rule:
        raise ValueError("invalid performance measurement")


def _real(x, lo=0, hi=1e15):
    return type(x) in (int, float) and lo <= x <= hi


@dataclass(frozen=True, slots=True)
class Service:
    """Thresholds are declared before reading B. They do not change Watcher."""

    first_ms: float
    end_ms: float
    policy: str

    def __post_init__(self):
        _check(
            _real(self.first_ms, 1e-9)
            and _real(self.end_ms, self.first_ms)
            and _text(self.policy)
        )


@dataclass(frozen=True, slots=True)
class Window:
    """Aggregate over exactly the accounting intervals in the requested group.

    Energy must come from a dedicated counter, with a matching device, epoch,
    and unrestarted sequence. Never interpolate from instantaneous power, use
    a device specification, or copy a whole-run bill into each subgroup.
    """

    binding: str
    source: str
    peak_bytes: int | None = None
    micro_usd: int | None = None
    counter_mj: tuple[int, int] | None = None

    def __post_init__(self):
        _check(_key(self.binding) and _key(self.source))
        _check(self.peak_bytes is None or _nat(self.peak_bytes, 1))
        _check(self.micro_usd is None or _nat(self.micro_usd))
        pair = self.counter_mj
        if pair is not None:
            _check(
                type(pair) is tuple
                and len(pair) == 2
                and all(_nat(x) for x in pair)
                and pair[0] < pair[1]
            )
        _check(any(x is not None for x in (self.peak_bytes, self.micro_usd, pair)))


def binding(scope, waves):
    """Include actual arm, device and sample identity in scope, not just load."""
    _check(_key(scope))
    return sha(encode([scope, waves]))


def measure(waves, service=None, *, scope=None, window=None):
    """Consume already graded requests. This does not authenticate answers."""
    _check(type(waves) in (list, tuple) and 1 <= len(waves) <= 16384)
    _check(service is None or type(service) is Service)
    _check(scope is None or _key(scope))
    if window is not None:
        _check(type(window) is Window and window.binding == binding(scope, waves))
    first, end, rate = [], [], []
    tokens = good = qualified = correct = 0
    widths = set()
    for wave in waves:
        _check(type(wave) is dict and type(wave.get("requests")) in (list, tuple))
        rows = wave["requests"]
        _check(
            _nat(wave.get("width"), 1, 65536)
            and len(rows) == wave["width"]
            and len(rows) + len(end) <= 1_000_000
        )
        widths.add(len(rows))
        duration = wave.get("elapsed_s")
        _check(_real(duration, 1e-12, 1e9))
        tail = 0.0
        for r in rows:
            _check(type(r) is dict and type(r.get("correct")) is bool)
            tt, lat, n = (
                r.get("ttft_ms"),
                r.get("latency_ms"),
                r.get("completion_tokens"),
            )
            _check(
                _real(tt, 1e-9)
                and _real(lat, tt)
                and _nat(n, 1 if r["correct"] else 0, 1 << 31)
            )
            first.append(tt)
            end.append(lat)
            tail = max(tail, lat)
            rate.append(n * 1000 / lat)
            tokens += n
            correct += r["correct"]
            if (
                service
                and r["correct"]
                and tt <= service.first_ms
                and lat <= service.end_ms
            ):
                good += n
                qualified += 1
        _check(duration >= tail / 1000)
    # Match the paired HTTP protocol, including built-in compensated summation.
    elapsed = sum(wave["elapsed_s"] for wave in waves)
    # Extra intervals after the last request count against capacity.
    result = {
        "tokens": tokens,
        "correct": correct,
        "requests": len(end),
        "elapsed_s": elapsed,
        "widths": sorted(widths),
        "output_tps": tokens / elapsed,
        "per_user_tps": statistics.median(rate),
        "requests_per_s": len(end) / elapsed,
        "accuracy": correct / len(end),
        "goodput_tps": None if service is None else good / elapsed,
        "good_tokens": None if service is None else good,
        "good_requests": None if service is None else qualified,
        "service": None
        if service is None
        else [service.policy, service.first_ms, service.end_ms],
        "window": None
        if window is None
        else {"binding": window.binding, "source": window.source},
        "peak_bytes": window.peak_bytes if window else None,
        "tokens_per_joule": None,
        "good_tokens_per_joule": None,
        "usd_per_million": None,
        "usd_per_good_million": None,
        "energy_mj": None,
        "micro_usd": window.micro_usd if window else None,
    }
    for key, values in (("ttft", first), ("latency", end)):
        values.sort()
        result[key + "_p50_ms"] = statistics.median(values)
        result[key + "_p95_ms"] = values[math.ceil(0.95 * len(values)) - 1]
        result[key + "_max_ms"] = values[-1]
    if window and window.counter_mj is not None:
        start, stop = window.counter_mj
        result.update(
            energy_mj=stop - start,
            tokens_per_joule=tokens * 1000 / (stop - start),
            good_tokens_per_joule=None
            if service is None
            else good * 1000 / (stop - start),
        )
    if window and window.micro_usd is not None:
        result.update(
            usd_per_million=window.micro_usd / tokens if tokens else None,
            usd_per_good_million=window.micro_usd / good if good else None,
        )
    return result


def frontier(candidates, *, objectives=BASIC):
    """Exact Pareto comparison in the specified projection, per order and load.

    Keep both repeats. An average cannot conceal losses. Omit an unavailable
    axis only by explicit projection and exclude incomplete configurations.
    Only quality/identity-verified arms are eligible. Passing Watcher is an
    independent question even for a non-dominated configuration.
    """
    _check(
        type(candidates) is dict
        and 1 <= len(candidates) <= 256
        and all(_text(k) for k in candidates)
    )
    _check(
        type(objectives) in (tuple, list)
        and 1 <= len(objectives) == len(set(objectives))
        and set(objectives) <= set(MAXIMUM + MINIMUM)
    )
    scope = grid = None
    axes = {}
    missing = {}
    for name, row in sorted(candidates.items()):
        _check(
            type(row) is dict
            and _key(row.get("scope"))
            and type(row.get("quality")) is bool
        )
        if scope is None:
            scope = row["scope"]
        _check(
            scope == row["scope"]
            and type(row.get("orders")) is dict
            and set(row["orders"]) == set(ORDERS)
        )
        view, values, absent = [], [], set()
        for order in ORDERS:
            loads = row["orders"][order]
            _check(
                type(loads) is dict
                and 1 <= len(loads) <= 128
                and all(_text(k) for k in loads)
            )
            for load, r in sorted(loads.items()):
                _check(
                    type(r) is dict
                    and type(r.get("widths")) is list
                    and r["widths"]
                    and all(_nat(v, 1) for v in r["widths"])
                )
                _check(
                    _nat(r.get("requests"), 1)
                    and _nat(r.get("correct"), 0, r["requests"])
                    and _nat(r.get("tokens"))
                )
                view.append([order, load, r["widths"], r["requests"], r.get("service")])
                if r["correct"] != r["requests"] or not row["quality"]:
                    absent.add("quality")
                for metric in objectives:
                    x = r.get(metric)
                    if x is None:
                        absent.add(metric)
                        continue
                    _check(_real(x, 0, 1e40))
                    values.append(x if metric in MAXIMUM else -x)
        if grid is None:
            grid = encode(view)
        _check(grid == encode(view))
        if absent:
            missing[name] = sorted(absent)
        else:
            axes[name] = values
    dominates = {}
    for k, v in axes.items():
        dominates[k] = [
            j
            for j, w in axes.items()
            if w != v and all(a >= b for a, b in zip(w, v, strict=True))
        ]
    return {
        "scope": scope,
        "objectives": list(objectives),
        "front": [k for k in axes if not dominates[k]],
        "dominated_by": dominates,
        "excluded": missing,
        "projection_only": True,
        "promote": False,
    }
