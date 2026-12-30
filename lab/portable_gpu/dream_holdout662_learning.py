"""Replay two fixed residency policies on the same fresh, ordered calls.

Independently count the owners from complete right-anchored tables. Compute
each prefix and each last-half forecast using rational numbers. The review
cannot change the training exposure, rerank on test outcomes, or install a
device policy.
"""

import json
from fractions import Fraction

from ironmule import expert_profile, expert_table
from ironmule import expert_residency as resident
from ironmule import expert_residency_curve as study
from ironmule._experience_store import encode, sha

from . import dream_holdout661_routes as routes
from . import dream_holdout661_verify as scope
from .dream_match import need

HISTORY = "74aeb17b05c21229b7ae8f44475f58f8869c64e522fab9e90f3265854823c883"
PLAN = "1233fca0ce6b80af2c8ca54a17bb974427703000c5f26fe2a19228ed26942385"
ORDER = ("small", "extended")
N = (22, 47)
COUNT = 768
K = 64
COST = 73728
COHORTS = {
    "55+55": (0,),
    "unequal": (1, 2, 3),
    "four": (4, 5),
    "eight": (6, 7),
    "sixteen": (8, 9),
    "delayed": tuple(range(10, 20)),
}
DELAYED = {
    "7+9": (10, 11),
    "10+6": (12, 13),
    "2+14": (14, 15),
    "5+11": (16, 17),
    "9+7": (18, 19),
}
same = scope.same


def _fraction(q):
    return [q.numerator, q.denominator]


def _select(totals):
    return sorted(range(COUNT), key=lambda i: (-totals[i], i))[:K]


def _sum(matrix):
    return list(map(sum, zip(*matrix, strict=True)))


def _benefits(block):
    rows = []
    reference = 0
    for counts in block:
        charges = [0] * 256
        for e, _, _, tag in expert_table.reference(tuple(counts)):
            if tag == 0:
                charges[e] += 8192
                reference += 45056
            elif 0 < tag <= 8:
                charges[e] += 12288
                reference += 53248
        rows.extend(charges)
    need(len(rows) == COUNT, "incomplete graph")
    return rows, reference


def _graphs(cases, frames, observed):
    same(observed, routes.bind(cases, frames))
    fresh = []
    groups = []
    for call, case in enumerate(cases):
        for j, block in enumerate(case["blocks"]):
            at = 3 * len(fresh)
            records = observed[at : at + 3]
            for i, rec in enumerate(records):
                need(
                    rec["call"] == call
                    and rec["segment"] == j
                    and rec["layer"] == i
                    and rec["map"] == sha(encode(block[i])),
                    "wrong call",
                )
            ref = sha(encode([PLAN, case["lengths"], records]))
            fresh.append(
                {
                    "split": "check",
                    "input": ref,
                    "repeat": 0,
                    "lengths": [records[0]["n"]],
                    "width": 8,
                    "layers": block,
                }
            )
            groups.append(call)
    need(
        len(groups) == 37 and sum(i["lengths"][0] for i in fresh) == 2831,
        "wrong tokens",
    )
    return fresh, groups


def panels(history, policy, cases, frames, observed):
    need(
        sha(history) == HISTORY and sha(encode(policy)) == scope.POLICY,
        "wrong historic choice",
    )
    expected = policy["decision"]
    need(
        expected["priority"] == "recent"
        and expected["capacity"] == K
        and policy["cold"] == K * COST,
        "precommit",
    )
    rows = json.loads(history)["observations"]
    need(len(rows) == 75, "incomplete exposure")
    checks, groups = _graphs(cases, frames, observed)
    source = sha(encode([HISTORY, scope.POLICY, PLAN, observed]))
    # Include the V571 calls outside both training windows in the contamination check.
    digests = {sha(encode(row)) for item in rows for row in item["layers"]}
    need(
        len(digests) == 225
        and all(
            sha(encode(row)) not in digests for item in checks for row in item["layers"]
        ),
        "repeated historical layer",
    )
    selected = []
    for name, length in zip(ORDER, N, strict=True):
        arm = expected["forecast"][name]
        same(arm["train"], length)
        heads = [item | {"split": "discovery"} for item in rows[:length]]
        data = (
            encode(
                {
                    "schema": expert_profile.SCHEMA,
                    "source": source,
                    "observations": heads + checks,
                }
            )
            + b"\n"
        )
        selected.append((data, sha(data), sha(encode(arm["planned"]))))
    return tuple(selected), groups


def _independent(arm, history, values):
    counts = [[x for layer in row["layers"] for x in layer] for row in history]
    savings = [_benefits(row["layers"])[0] for row in history]
    horizon = savings[len(savings) // 2 :]
    reward = _sum(horizon)
    totals = _sum(savings)
    choices = {
        "sector": _select(totals),
        "accesses": _select(_sum([[int(x > 0) for x in row] for row in counts])),
        "assignments": _select(_sum(counts)),
        "recent": _select(reward),
        "grid": list(range(0, COUNT, 12)),
    }
    same(arm["planned"]["choices"], choices)
    recent = sum(reward[i] for i in choices["recent"])
    same(arm["recent_estimate"], [recent * len(values), len(horizon)])
    same(
        arm["planned"]["per_graph_forecast"],
        [sum(totals[i] for i in choices["sector"]), len(history)],
    )
    return choices, Fraction(*arm["recent_estimate"])


def _cross(values, groups, choices):
    totals = _sum(values)
    top = _select(totals)
    best = sum(totals[i] for i in top)
    cohort = {
        k: [i for i, t in enumerate(groups) if t in subset]
        for k, subset in (COHORTS | DELAYED).items()
    }
    review = {}
    for name, picks in (
        choices | {"hindsight_bound": top, "uniform_mean": list(range(COUNT))}
    ).items():
        div = len(picks) // K
        series = [sum(row[i] for i in picks) for row in values]
        positive = 0
        negative = 0
        for i in picks:
            positive += int(totals[i] > COST)
            negative += int(totals[i] < COST)
        first = next(
            (k for k in range(1, len(series) + 1) if sum(series[:k]) > K * COST * div),
            None,
        )

        def price(number, div=div):
            return _fraction(Fraction(number, div))

        summary = {
            "warm_regions": price(sum(series)),
            "cold_net_regions": price(sum(series) - K * COST * div),
            "first_positive_balance_graph": first,
            "loss_to_hindsight": price(best * div - sum(series)),
            "positive_pairs": price(positive),
            "negative_pairs": price(negative),
            "zero_pairs": price(len(picks) - negative - positive),
        }
        subtotals = {
            k: sum(series[i] for i in members) for k, members in cohort.items()
        }
        need(
            sum(subtotals[k] for k in COHORTS) == sum(series)
            and sum(subtotals[k] for k in DELAYED) == subtotals["delayed"],
            "overlapping cohorts",
        )
        calls = [
            sum(s for s, g in zip(series, groups, strict=True) if g == i)
            for i in range(len(scope.LENGTHS))
        ]
        review[name] = {
            "metrics": summary,
            "cohorts": {k: price(v) for k, v in subtotals.items()},
            "calls": list(map(price, calls)),
            "overlap": price(len(set(top) & set(picks))),
        }
    return review, top


def analyze(samples, groups, policy):
    need(sha(encode(policy)) == scope.POLICY, "forecast changed")
    same(groups, [i for i, row in enumerate(scope.WIDTHS) for _ in row])
    result = study.compare(*samples, K)
    need(result["graphs"] == 37 and result["fixed_policy"] == "recent", "wrong horizon")
    reports = {}
    diagnostics = {}
    forecast = policy["decision"]["forecast"]
    for sample, name, length in zip(samples, ORDER, N, strict=True):
        data, identity, _ = sample
        report = resident.report(data, identity, K)
        need(
            sha(encode(report)) == result[name]["report_sha256"]
            and report["check_order"] == result["check_order"],
            "recomputed outcome changed",
        )
        rows = json.loads(data)["observations"]
        measures, origin = zip(
            *[_benefits(row["layers"]) for row in rows[length:]], strict=True
        )
        choices, predicted = _independent(forecast[name], rows[:length], measures)
        tested, top = _cross(measures, groups, choices)
        same({k: v["metrics"] for k, v in tested.items()}, report["methods"])
        current = result[name]
        same(current["forecast"], _fraction(predicted))
        warm = Fraction(*current["recent"]["warm_regions"])
        same(current["actual_minus_expected"], _fraction(warm - predicted))
        need(
            sum(origin) == report["original_regions"]
            and sum(map(sum, measures)) == report["full_copy_warm_regions"],
            "wrong global accounting",
        )
        need(
            report["capacity_bytes"] == 72 << 20
            and report["full_copy_bytes"] == 864 << 20
            and report["ideal_conversion_regions"] == K * COST,
            "wrong allocation",
        )
        margins = {
            k: _fraction(warm - Fraction(*v["metrics"]["warm_regions"]))
            for k, v in tested.items()
            if k not in ("hindsight_bound", "recent")
        }
        same(current["margin"], margins)
        need(
            current["above_controls"] == all(x > 0 for x, _ in margins.values())
            and current["positive_after_conversion"] == (warm > K * COST),
            "wrong sign",
        )
        reports[name] = report
        diagnostics[name] = {
            "metrics": tested,
            "oracle": sha(encode(top)),
            "history_sha256": sha(encode(rows[:length])),
        }
    left, right = (diagnostics[name] for name in ORDER)
    same(left["oracle"], right["oracle"])
    for k in ("uniform_mean", "hindsight_bound", "grid"):
        same(left["metrics"][k], right["metrics"][k])
    delta = [
        a[0] - b[0]
        for a, b in zip(
            right["metrics"]["recent"]["calls"],
            left["metrics"]["recent"]["calls"],
            strict=True,
        )
    ]
    same(result["regret_reduction"], [sum(delta), 1])
    good = (
        sum(delta) > 0
        and result["extended"]["above_controls"]
        and result["extended"]["positive_after_conversion"]
    )
    same(result["next"], "independent_replication" if good else "pause")
    return {
        "curve": result,
        "calls": delta,
        "checks": diagnostics,
        "groups": groups,
    }, reports
