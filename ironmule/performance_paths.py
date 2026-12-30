"""Observed HTTP makespans, independent of hypothetical GPU time accounting."""

from __future__ import annotations

from fractions import Fraction

from . import critical_path as cp
from ._experience_store import encode, sha
from .performance_metrics import measure


def wave(raw):
    """Model the observed per-request first/remaining intervals and final join.

    Paths run in parallel and share a start epoch. The actual engine may have
    hidden queue, CPU or GPU dependencies. These projections intentionally
    hold all observed downstream intervals fixed. Never call TTFT 'prefill'.
    """
    receipt = measure([raw])
    steps = []
    spans = []
    for i, r in enumerate(raw["requests"]):
        first, end = (round(r[k] * 1e6) for k in ("ttft_ms", "latency_ms"))
        if not 0 < first <= end:
            raise ValueError("unresolvable request clock")
        # 'wait' denotes the client's outstanding request, not server idle.
        name = "request-" + str(i)
        early = cp.Span("to_first", "wait", 0, first)
        spans.append(early)
        steps.append(cp.Step(name, early))
        if first < end:
            late = cp.Span("after_first", "wait", first, end)
            spans.append(late)
            steps.append(cp.Step(name + "-end", late, (name,)))
    wall = round(receipt["elapsed_s"] * 1e9)
    graph = cp.Timeline(wall, tuple(steps))
    clock = cp.occupancy(wall, spans)
    chosen = graph.critical()
    costs = {}
    for family in ("to_first", "after_first"):
        costs[family] = {
            "observed_one_longest_request_ns": chosen["work_ns"].get(family, 0),
            "exclusive_ns": clock["families"].get(family, {}).get("exclusive_ns", 0),
            "elimination_ns": graph.opportunity(family)["removable_ns"]
            if family in graph.families
            else 0,
            "halving_ns": wall - graph.project({family: Fraction(1, 2)})["projected_ns"]
            if family in graph.families
            else 0.0,
        }
    return {
        "wall_ns": wall,
        "uncovered_ns": clock["uncovered_ns"],
        "between_phases_ns": clock["parallel_families_ns"],
        "summed_request_ns": clock["work_ns"],
        "tokens": receipt["tokens"],
        "requests": receipt["requests"],
        "scenario": costs,
        "source": sha(
            encode(
                [
                    [r["ttft_ms"], r["latency_ms"], r["completion_tokens"]]
                    for r in raw["requests"]
                ]
            )
        ),
    }


def merge(rows):
    if not rows:
        raise ValueError("missing waves")
    result = {
        k: sum(r[k] for r in rows)
        for k in (
            "wall_ns",
            "uncovered_ns",
            "between_phases_ns",
            "summed_request_ns",
            "tokens",
            "requests",
        )
    }
    result["scenario"] = {
        f: {k: sum(r["scenario"][f][k] for r in rows) for k in row}
        for f, row in rows[0]["scenario"].items()
    }
    if (
        sum(x["exclusive_ns"] for x in result["scenario"].values())
        + result["between_phases_ns"]
        + result["uncovered_ns"]
        != result["wall_ns"]
        or sum(
            x["observed_one_longest_request_ns"] for x in result["scenario"].values()
        )
        + result["uncovered_ns"]
        != result["wall_ns"]
        or sum(x["elimination_ns"] for x in result["scenario"].values())
        > result["wall_ns"]
    ):
        raise ValueError("HTTP clock overlap")
    result["source"] = sha(encode([x["source"] for x in rows]))
    return result


def panel(result):
    """Keep actual non-overlapping waves; report aggregate once per arm."""
    copy = [wave(w) for w in result["copy_waves"]]
    mixed = [wave(w) for w in result["quality_waves"]]
    if not copy or not mixed:
        raise ValueError("partial HTTP panel")
    return {
        "copy": merge(copy),
        "mixed": merge(mixed),
        "all": merge(copy + mixed),
        "widths": {
            str(w): merge([r for r in copy if r["requests"] == w])
            for w in sorted({r["requests"] for r in copy})
        },
        "mixed_waves": mixed,
        "basis": "conditional_independent_request_paths",
        "internal_dependencies": None,
        "gpu_ns": None,
        "hardware_maximum": False,
    }


def summary(panel):
    """Disjoint phase and workload totals for the next local experiment."""
    all_work = panel["all"]
    total = all_work["wall_ns"]
    return {
        "source": all_work["source"],
        "wall_ns": total,
        "requests": all_work["requests"],
        "widths_ns": {k: x["wall_ns"] for k, x in panel["widths"].items()},
        "mixed_ns": [x["wall_ns"] for x in panel["mixed_waves"]],
        "overlap_ns": all_work["between_phases_ns"],
        "uncovered_ns": all_work["uncovered_ns"],
        "halving_ns": {k: x["halving_ns"] for k, x in all_work["scenario"].items()},
        "elimination_ns": {
            k: x["elimination_ns"] for k, x in all_work["scenario"].items()
        },
    }
