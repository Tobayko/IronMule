"""Explain elapsed time changes without treating every earlier loss as a kernel cost."""

from statistics import mean

from ironmule import operator_transfer, prefill_feedback
from ironmule._experience_store import encode, sha

from . import dream_head108_check as check
from .dream_match import need

AUX = "9c7f6b8696f88b25dbf8ab1a2a645bcbc66c769cf7701435267a77b3b3f12777"


def costs(record):
    """Native timers are disjoint subintervals of synchronous engine calls."""
    check.validate_calls(record)
    calls = record["calls"]
    idx = record["pair"]["ordinal"]

    def direct(call):
        return call[3][1] if call[3] else 0

    pair = record["pair"]["ns"]
    wave = record["wave_ns"]
    head = sum(map(direct, calls))
    pair_head = direct(calls[idx])
    need(0 < pair_head < pair and pair_head <= head < wave, "missing projection")
    return {
        "projection": head,
        "remainder": wave - head,
        "wave": wave,
        "pair_projection": pair_head,
        "pair_remainder": pair - pair_head,
        "pair": pair,
        "prefill_projection": sum(direct(c) for c in calls if c[0]),
        "decode_projection": sum(direct(c) for c in calls if not c[0]),
    }


def partition(triple):
    need(
        [r["arm"] for r in triple] in (["A", "B", "AA"], ["B", "A", "AA"]),
        "incomplete order",
    )
    need(len({r["inputs"] for r in triple}) == 1, "changed input")
    raw = {x["arm"]: x for x in triple}
    clocks = {k: costs(v) for k, v in raw.items()}
    b = clocks["B"]
    deltas = {}
    for arm in ("A", "AA"):
        delta = {k: v - b[k] for k, v in clocks[arm].items()}
        need(
            delta["wave"] == delta["projection"] + delta["remainder"]
            and delta["pair"] == delta["pair_projection"] + delta["pair_remainder"]
            and delta["projection"]
            == delta["prefill_projection"] + delta["decode_projection"],
            "clock mismatch",
        )
        deltas[arm] = delta
    actual = []
    for a, c, aa in zip(*(raw[k]["calls"] for k in ("A", "B", "AA")), strict=True):
        need(
            a[:2] == c[:2] == aa[:2] and bool(a[3]) == bool(c[3]) == bool(aa[3]),
            "changed route",
        )
        if c[3]:
            actual.append([c[1], 1 - c[3][1] / min(a[3][1], aa[3][1])])
    return {
        "clocks_ns": clocks,
        "saved_ns": deltas,
        "all_projections_faster_in_sum": all(
            d["projection"] > 0 for d in deltas.values()
        ),
        "target_projection_faster": all(
            d["pair_projection"] > 0 for d in deltas.values()
        ),
        "wave_gap_exceeds_selected_work": any(
            c["wave"] <= b["remainder"] for c in (clocks["A"], clocks["AA"])
        ),
        "no_causal_attribution": True,
    }, actual


def calibrate(rows, model, observed):
    need(sha(encode(model)) == AUX, "changed auxiliary forecast")
    train = [
        [r["width"], *[p["savings"] for p in r["orders"]]]
        for r in rows
        if r["width"] < 8
    ]
    frozen = operator_transfer.fit(train)
    need(
        model["training"] == train and encode(frozen) == encode(model["fitted"]),
        "changed model",
    )
    return operator_transfer.audit(frozen, observed)


def diagnose(data):
    timed = data["timed108"]["records"]
    report = data["comparison108"]
    forecast = data["claim108"]["forecast"]
    need(encode(check.compare(timed)) == encode(report), "changed verdict")
    audit = prefill_feedback.lesson(report, forecast["pair_prediction"])
    observations = []
    cases = []
    error = []
    null = []
    for i in range(6):
        order = []
        evidence = []
        for start in (6 * i, 6 * i + 3):
            part, actual = partition(timed[start : start + 3])
            order.append(part)
            evidence.append(actual)
        observations.append(evidence)
        score = audit["cases"][i]
        mixed = score["case"][2] > 0
        if mixed:
            pred = forecast["wave_prediction_mixed"][i - 3]
            for direction in score["contrasts"]:
                truth = direction["wave"]["observed_saving"]
                error.append(abs(pred - truth))
                null.append(abs(truth))
        cases.append(
            {
                "case": score["case"],
                "directions": order,
                "target_projection": all(d["target_projection_faster"] for d in order),
                "sum_projections": all(
                    d["all_projections_faster_in_sum"] for d in order
                ),
                "pair": score["repeated_pair_gain"],
                "wave": all(r["wave"]["ahead_of_both"] for r in score["contrasts"]),
                "all_clocks": score["passes_isolated_clocks"],
            }
        )
    return {
        "cases": cases,
        "pair_audit": audit,
        "mixed_wave_mae": mean(error),
        "zero_mixed_wave_mae": mean(null),
        "operator_audit": calibrate(
            data["comparison"]["rows"], data["calibration"], observations
        ),
        "adopt": False,
        "service_gain": None,
        "gpu_effect": None,
    }
