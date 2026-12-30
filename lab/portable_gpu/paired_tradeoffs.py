"""Audit warm A40 trade-offs without changing a worker or its qualification.

Three rotating pairs per width can expose a conflicting objective. They
are not three independent GPUs. A timing advantage cannot offset losing a
previously correct answer. Grading and performance prompts are disjoint.
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from statistics import median

from . import paired_audit as audit
from . import paired_memory
from .paired_audit import require

RATES = ("tokens_per_second", "requests_per_second")
WAITS = ("ttft_median_ms", "ttft_p95_ms")
STREAM = ("tpot_median_ms", "tpot_p95_ms", "first_gap_p95_ms", "max_gap_p95_ms")


def _timed(rows, hourly):
    """Total cost over total work. Do not average the reciprocals of rates."""
    tokens = sum(r["completion_tokens"] for r in rows)
    seconds = sum(Decimal(str(r["wall_s"])) for r in rows)
    require(seconds > 0 and tokens > 0, "missing timed traffic")
    cost = None
    if hourly is not None:
        require(
            type(hourly) is Decimal and hourly.is_finite() and 0 < hourly <= 1000000,
            "invalid tariff",
        )
        cost = float(hourly * seconds * 1000000 / (3600 * tokens))
        require(0 < cost < float("inf"), "unrepresentable projection")
    return {
        "seconds": float(seconds),
        "tokens": tokens,
        "projected_usd_per_million": cost,
    }


def _answers(a, b):
    x, y = a["quality"]["answers"], b["quality"]["answers"]
    require(x.keys() == y.keys() and len(x) == 18, "different questions")
    return sum(y[k] and not x[k] for k in x), sum(x[k] and not y[k] for k in x)


def _gguf_reasons(a, b, lost):
    # Recompute the decision from audited row values, independently of
    # compare.evaluate and the serialized per-load and per-pair findings.
    answers = b["quality"]["answers"]
    flags = set()
    if a["generation"] != b["generation"]:
        flags.add("generated_lengths_or_stops_differ")
    if a["tokens_per_second"] / b["tokens_per_second"] < 1.03:
        flags.add("throughput_margin")
    if a["ttft_p95_ms"] > b["ttft_p95_ms"]:
        flags.add("first_token_regressed")
    if a["requests_per_second"] < b["requests_per_second"]:
        flags.add("request_rate_regressed")
    if lost:
        flags.add("quality_regressed")
    for group in ("facts", "arithmetic", "extraction"):
        if not any(value and f":{group}-" in name for name, value in answers.items()):
            flags.add("uninformative_quality_reference")
    return sorted(flags)


def _axis(rows, metric):
    ratios = [a[metric] / b[metric] for a, b in rows]
    return {
        "ratios": ratios,
        "median": median(ratios),
        "ironmule_ahead": sum((r > 1 if metric in RATES else r < 1) for r in ratios),
        "vllm_ahead": sum((r < 1 if metric in RATES else r > 1) for r in ratios),
    }


def _panel(left, right, hourly, gguf):
    require(
        all([r["repeat"] for r in side] == [0, 1, 2] for side in (left, right)),
        "round order",
    )
    pairs = list(zip(left, right, strict=True))
    require(len({r["concurrency"] for r in left + right}) == 1, "mixed loads")
    timed = {
        name: _timed(group, hourly)
        for name, group in zip(audit.ENGINES, (left, right), strict=True)
    }
    questions = [_answers(a, b) for a, b in pairs]
    same = [a["generation"] == b["generation"] for a, b in pairs]
    flags = (
        [
            _gguf_reasons(a, b, lost)
            for (a, b), (lost, _) in zip(pairs, questions, strict=True)
        ]
        if gguf
        else None
    )
    lost = sum(k for k, _ in questions)
    gained = sum(k for _, k in questions)
    ratios = {}
    frontier = None
    if all(same):
        for metric in RATES + WAITS:
            ratios[metric] = _axis(pairs, metric)
        if gguf and all(
            r["tpot_censored_requests"] == r["gaps_censored_requests"] == 0
            for r in left + right
        ):
            for metric in STREAM:
                ratios[metric] = _axis(pairs, metric)
        # Compare answers by identity and each paired measurement separately.
        # Neither an average nor aggregate accuracy may hide a loss.
        if not gguf or all(k in ratios for k in STREAM):
            x = gained + sum(axis["ironmule_ahead"] for axis in ratios.values())
            y = lost + sum(axis["vllm_ahead"] for axis in ratios.values())
            frontier = (
                ["ironmule"]
                if x and not y
                else ["vllm"]
                if y and not x
                else list(audit.ENGINES)
            )
    return {
        "timed": timed,
        "matched_rounds": same,
        "lost": lost,
        "gained": gained,
        "round_reasons": flags,
        "paired": ratios,
        "nondominated_on_recorded_axes": frontier,
    }


def _cross_check(report, width, cell):
    verdict = report["verdict"]
    issued = verdict["by_opponent"]["vllm"]["by_concurrency"][str(width)]
    checks = [r for r in verdict["comparisons"] if r["concurrency"] == width]
    require([r["repeat"] for r in checks] == [0, 1, 2], "missing comparison")
    flags = cell["round_reasons"]
    require(
        flags == [sorted(r["reasons"]) for r in checks], "inconsistent round verdict"
    )
    reasons = sorted(set().union(*flags))
    status = (
        "incomplete"
        if not all(cell["matched_rounds"])
        else "does_not_qualify"
        if reasons
        else "qualifies"
    )
    require(
        issued["reasons"] == reasons
        and issued["status"] == status
        and issued["lost_answers"] == cell["lost"],
        "inconsistent load verdict",
    )
    all_faster = not reasons and all(
        cell["paired"].get(k, {}).get("ironmule_ahead") == 3
        for k in RATES + WAITS + STREAM
    )
    require(
        issued["faster_on_all_metrics"] is all_faster, "inconsistent strict verdict"
    )
    cell.update(status=status, faster_on_all_metrics=all_faster)


def review(calibration, gguf, awq=None, *, hourly=None):
    """Compare only within a panel. Never infer goodput from separate grades."""
    paired_memory.verify(calibration, gguf, awq, require_repeatable=True)
    results = {"gguf": audit.audit(gguf)} if awq is None else audit.together(gguf, awq)
    panels = {}
    for tag, summary in results.items():
        same = tag == "gguf"
        rows, field, names = (
            (gguf["runs"], "engine", audit.ENGINES)
            if same
            else (awq["measurements"], "deployment", audit.DEPLOYMENTS)
        )
        cells = {}
        for width in audit.WIDTHS:
            left, right = [
                [r for r in rows if r[field] == actor and r["concurrency"] == width]
                for actor in names
            ]
            cell = _panel(left, right, hourly, same)
            reported = summary["loads"][str(width)]
            require(
                all(cell[k] == reported[k] for k in ("lost", "gained"))
                and cell["paired"].get(RATES[0], {}).get("median")
                == reported["median_paired_tps_ratio"],
                "inconsistent paired metrics",
            )
            if same:
                _cross_check(gguf, width, cell)
            cells[str(width)] = cell
        panels[tag] = {"scope": summary["scope"], "loads": cells}
    return {
        "schema": "ironmule.a40-tradeoffs/1",
        "admission": False,
        "g2": False,
        "hourly_usd": str(hourly) if hourly is not None else None,
        "panels": panels,
        "goodput_tps": None,
        "tokens_per_joule": None,
        "scope": "Timed requests only. Excludes startup, calibration, grading and idle time.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--awq", type=Path)
    parser.add_argument(
        "--hourly-usd",
        type=Decimal,
        help="Positive constant tariff for a warm-traffic projection",
    )
    args = parser.parse_args()
    reports = [
        audit.read(p) for p in (args.calibration, args.gguf, args.awq) if p is not None
    ]
    print(
        json.dumps(
            review(*reports, hourly=args.hourly_usd),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
