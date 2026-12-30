"""Separate operational eligibility, two-control arithmetic and research admission."""

from collections import Counter
from fractions import Fraction
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_dense_study as first
from . import dream_equal426_study as trial

same = trial.same
vector = trial.vector


def _summary(rows):
    exact = []
    for row in rows:
        a, b, aa = row["elapsed"]
        baseline = min(a, aa)
        exact.append(
            (Fraction(baseline - b, baseline), Fraction(abs(a - aa), baseline))
        )
    return {
        "n": len(rows),
        "passed": sum(v["won"] for v in rows),
        "beat_spread": sum(v["exceeds_spread"] for v in rows),
        "median": float(median(v[0] for v in exact)),
        "worst": float(min(v[0] for v in exact)),
        "floor_ok": median(v[0] for v in exact) >= Fraction(1, 25),
        "above_drift": median(v[0] for v in exact) > median(v[1] for v in exact),
        "median_drift": float(median(v[1] for v in exact)),
        "worker_median": median(v["worker_saved"] for v in rows),
        "worker_wins": sum(v["worker_saved"] > 0 for v in rows),
        "total_ns": [sum(v["elapsed"][k] for v in rows) for k in range(3)],
        "cpu_ns": [sum(v["cpu"][k] for v in rows) for k in range(3)],
    }


def _task(index, sizes, gold, values):
    plan = trial.probe.mapping(gold["snapshot"], sizes)
    before, kept = plan.tiles(6)
    arms = []
    vector(values, 3)
    for arm in range(1, 9):
        directions = []
        pairs = []
        for cycle, records in enumerate(values):
            vector(records, 48)
            order = trial.probe.order(index, cycle)
            same([v[0] for v in records], order)
            start = order.index(arm) - 1
            pair = records[start : start + 6]
            a, b, aa, y, x, xx = pair
            same([a[0], b[0], aa[0], y[0], x[0], xx[0]], [0, arm, 0, arm, 0, 0])
            same([z[5] for z in (a, aa, x, xx)], [0] * 4)
            same([b[5], y[5]], [1 if kept < before else 2] * 2)
            directions.extend([first.row([a, b, aa]), first.row([x, y, xx])])
            pairs.append({"slot": start // 6, "runs": pair})
        summary = _summary(directions)
        orders = [_summary(directions[k::2]) for k in range(2)]
        reasons = []
        if kept >= before:
            reasons.append("no_work_removed")
        if summary["passed"] != 6:
            reasons.append("time_loss")
        if not summary["floor_ok"]:
            reasons.append("median_below_4_percent")
        if not all(v["above_drift"] for v in orders):
            reasons.append("control_spread")
        arms.append(
            {
                "program": arm,
                "summary": summary,
                "orders": orders,
                "directions": directions,
                "eligible": not reasons,
                "reasons": reasons,
                "pairs": pairs,
                "charged_ns": sum(v[6] for row in pairs for v in row["runs"]),
            }
        )
    return {
        "case": index,
        "sizes": list(sizes),
        "rows": sum(sizes),
        "kept": len(plan.rows),
        "tiles": [before, kept],
        "input": sha(encode(gold["inputs"])),
        "projection": sha(encode(gold["snapshot"])),
        "arms": arms,
    }


def evaluate(raw, fold, pin):
    gate, gold, observations, costs = trial.replay(raw, fold, pin, timed=True)
    tasks = [
        _task(i, sizes, gold[i], observations[i])
        for i, sizes in enumerate(trial.probe.CASES[fold])
    ]
    reports = []
    candidates = []
    for arm in range(1, 9):
        rows = [t["arms"][arm - 1] for t in tasks]
        directions = [d for row in rows for d in row["directions"]]
        summary = _summary(directions)
        same(summary["n"], 48)
        orders = [_summary(directions[k::2]) for k in range(2)]
        worst = min(x["summary"]["median"] for x in rows)
        reasons = dict(Counter(r for x in rows for r in x["reasons"]))
        if not all(v["above_drift"] for v in orders):
            reasons["pooled_control_spread"] = 1
        reports.append(
            {
                "program": arm,
                "overall": summary,
                "orders": orders,
                "minimum_task_median": worst,
                "reasons": reasons,
                "passed": not reasons,
            }
        )
        if not reasons:
            candidates.append((worst, summary["median"], -arm))
    nominee = None
    if fold:
        nominee = trial.load(raw, "forecast427")["nominee"]
        expected = trial.load(raw, "attest426")["nominee"]
        same(nominee, expected)
    elif candidates:
        nominee = -max(candidates)[2]
    selected_ok = nominee is not None and reports[nominee - 1]["passed"]
    return {
        "scope": "first_q8_0_2048_8192_operator_only",
        "plan": pin,
        "samples": sum(len(c) for cases in observations.values() for c in cases),
        "rows": sum(sum(s) for s in trial.probe.CASES[fold]),
        "verified_outputs": sum(sum(s) for s in trial.probe.CASES[fold])
        * 3
        * 48
        * 8192,
        "task_digest": sha(encode(tasks)),
        "witness": gate["snapshot"],
        "nominee": nominee,
        "held_out": bool(fold),
        "admitted_for_research": bool(fold and selected_ok),
        "new_nomination_allowed": not fold,
        "reports": reports,
        "resources": costs,
        "finished": costs["finished"],
        "g2": False,
        "adopt": False,
        "hardware_transfer": False,
        "usd": 0,
    }, tasks
