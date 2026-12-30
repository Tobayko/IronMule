"""Conservative transfer and timing diagnostics. No Watcher or serving authority."""

from __future__ import annotations

import math

from ._experience_store import encode, sha

VERSION = "paired-drift-v1"
ORDERS = ("A,B,AA", "B,A,AA")
TIMES = ("ttft_ms", "latency_ms")
CONTROL = ("A", "AA")


def review(rows, warnings, metrics):
    """Filter the original warning, never increase it or pick a substitute metric."""
    lookup = {sha(encode(plan)): rates for plan, rates in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate paired strategy")
    supported = {}
    decisions = []
    for hint in warnings:
        axis, plan = hint["axis"], hint["plan"]
        key = sha(encode(plan))
        j = metrics.index(hint["metric"])
        margins, gaps = [], []
        for own, peer in zip(lookup[key], lookup[hint["peer"]], strict=True):
            a, b, aa = map(math.log, own[j])
            u, v, uu = map(math.log, peer[j])
            best = b - min(a, aa)
            margins.append(min(v - b, -best, v - max(u, uu) - best))
            gaps.extend((abs(a - aa), abs(u - uu)))
        margin, spread = round(min(margins), 9), round(max(gaps), 9)
        if margin > spread:
            supported.setdefault(axis, set()).add(plan[axis])
        decisions.append(
            dict(
                axis=axis,
                plan=key,
                peer=hint["peer"],
                metric=hint["metric"],
                margin=margin,
                spread=spread,
                decision="keep" if margin > spread else "drift",
            )
        )
    kept = []
    for hint, entry in zip(warnings, decisions, strict=True):
        if entry["decision"] == "keep":
            if len(supported[hint["axis"]]) > 1:
                entry["decision"] = "conflict"
            else:
                kept.append(hint)
    return kept, dict(version=VERSION, decisions=decisions, causal_proof=False)


def _require(test):
    if not test:
        raise ValueError("unverified mixed timing diagnostic")


def project(archive):
    """Minimal replay evidence, only after the full HTTP verdict has been checked."""
    _require(archive["scope"]["runtime"]["short_wave"] == "short-first-v1")
    periods = []
    for period in archive["rounds"]:
        arms = []
        for arm in period["arms"]:
            result = arm["result"]
            _require(result["passed"] is True and result["seed"] == period["seed"])
            copies = result["copy_waves"]
            _require(
                [w["width"] for w in copies]
                == [2, 2, 4, 4, 8, 8, 16, 16, 8, 8, 4, 4, 2, 2]
            )
            waves = result["quality_waves"]
            states = [
                arm["before"],
                *(w["worker"] for w in (*copies, *waves)),
                arm["after"],
            ]
            marks = []
            for state in states:
                counters = state["prefill"]
                _require(type(counters) is dict)
                if arm["name"] == "B":
                    n = counters["profile_pair_short"]
                    _require(type(n) is int and n >= 0)
                    marks.append(n)
                else:
                    _require("profile_pair_short" not in counters)
            rows = []
            for w, width in zip(waves, (16, 2), strict=True):
                _require(w["width"] == len(w["requests"]) == width)
                for r in w["requests"]:
                    _require(r["correct"] is True and r["finish_reason"] == "stop")
                    rows.append(
                        [
                            sha(encode([r["key"], r["prompt_sha256"]])),
                            r["prompt_tokens"],
                            r["completion_tokens"],
                            r["ttft_ms"],
                            r["latency_ms"],
                        ]
                    )
                _require(w["elapsed_s"] == max(row[-1] for row in rows[-width:]) / 1000)
            arms.append({"arm": arm["name"], "marks": marks, "rows": rows})
        periods.append({"seed": period["seed"], "arms": arms})
    return periods


def diagnose(periods):
    """Fixed-output, zero-duration final pair. No gain attributed to the short path."""
    reports = []
    active = True
    for period, seed, order in zip(periods, (44021, 44117), ORDERS, strict=True):
        _require(type(period["seed"]) is int and period["seed"] == seed)
        arms = period["arms"]
        _require([a["arm"] for a in arms] == order.split(","))
        tasks = None
        clocks, tokens, ends = {}, {}, {}
        for arm in arms:
            key, rows, marks = arm["arm"], arm["rows"], arm["marks"]
            if key == "B":
                _require(
                    len(marks) == 18
                    and all(type(n) is int and n >= 0 for n in marks)
                    and marks == sorted(marks)
                )
                active &= marks == [0] * 16 + [1, 1]
            else:
                _require(marks == [])
            _require(len(rows) == 18)
            for identity, prompt, count, first, end in rows:
                _require(
                    type(identity) is str
                    and len(identity) == 64
                    and all(type(x) is int and x > 0 for x in (prompt, count))
                    and all(
                        type(x) in (int, float) and math.isfinite(x)
                        for x in (first, end)
                    )
                    and 0 < first <= end
                )
            current = [r[:2] for r in rows]
            _require(
                len({r[0] for r in rows}) == 18
                and [r[1] for r in rows[-2:]] == [55, 26]
                and (tasks is None or tasks == current)
            )
            tasks = current
            tokens[key] = sum(r[2] for r in rows)
            clocks[key] = {
                metric: [r[i] for r in rows] for i, metric in enumerate(TIMES, 3)
            }
            ends[key] = [max(r[4] for r in group) for group in (rows[:16], rows[16:])]
        early, blocked = {}, {}
        for metric in TIMES:
            first = clocks["B"][metric][:16]
            gaps = [
                t - clocks[a][metric][i] for a in CONTROL for i, t in enumerate(first)
            ]
            early[metric] = dict(
                better=sum(x < 0 for x in gaps),
                tie=gaps.count(0),
                worse=sum(x > 0 for x in gaps),
            )
            # Nearest-rank p95 of 18 requests is request 18 in sorted order.
            blocked[metric] = any(max(first) > max(clocks[a][metric]) for a in CONTROL)
        ceiling = tokens["B"] / (ends["B"][0] / 1000)
        blocked["output_tps"] = any(
            ceiling < tokens[a] / sum(t / 1000 for t in ends[a]) for a in CONTROL
        )
        reports.append(
            dict(
                order=order,
                early=early,
                blocked=blocked,
                end_delta_ms={
                    a: [x - y for x, y in zip(ends["B"], ends[a], strict=True)]
                    for a in CONTROL
                },
            )
        )
    return {
        "version": VERSION,
        "confirmed_late": active,
        "orders": reports if active else [],
        "causal_proof": False,
        "fixed_tokens": True,
    }


def timing(archive):
    try:
        return diagnose(project(archive))
    except (KeyError, TypeError, IndexError, ArithmeticError, ValueError) as error:
        raise ValueError("invalid mixed timing archive") from error
