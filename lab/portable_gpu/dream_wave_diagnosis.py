"""Falsification across orders and profiles. A research clue never changes a gate."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_wave as plan

need = plan.need


def split_effect(block, key):
    r = block["arms"]
    y = {k: x[key] for k, x in r.items()}
    spread = abs(y["A"] - y["X"])
    effects = {a: y[a] - y["F"] for a in plan.SPLITS}
    return {
        "delta_ns": effects,
        "interaction_ns": y["U"] - y["R"] - y["S"] + y["F"],
        "control_gap_ns": spread,
        "above_gap": all(v > spread for v in effects.values()),
        "positive": all(v > 0 for v in effects.values()),
    }


def copy_effect(cells):
    def contrast(x, y):
        return [a - b for a, b in zip(cells[x], cells[y], strict=True)]

    return {
        "five_minus_one": {n: contrast(n + ".5", n + ".1") for n in ("55", "26")},
        "long_minus_short": {d: contrast("55." + d, "26." + d) for d in ("1", "5")},
    }


def errors_by_task(rows):
    results = {}
    for role in ("all_16", "55_26", "copy"):
        failures = Counter()
        correct = 0
        for b in rows:
            if (b["load"] if b["load"] in plan.LOADS[:2] else "copy") != role:
                continue
            for arm in b["arms"].values():
                correct += arm["correct"]
                failures.update(arm["failures"])
        results[role] = {
            "correct": correct,
            "errors": dict(failures),
            "answers": correct + sum(failures.values()),
        }
    return results


def analyze(cpu):
    rows = cpu["blocks"]
    need(
        [(r["seed"], r["load"], r["direction"]) for r in rows]
        == [x[:3] for x in plan.schedule()],
        "block coverage",
    )
    main = [r for r in rows if r["load"] == "all_16"]
    effects = []
    for b in main:
        f = b["arms"]["F"]
        path = f["path"]
        need(sum(path.values()) == f["last55"], "path partition")
        effects.append(
            {
                "seed": b["seed"],
                "direction": b["direction"],
                "shared_fraction": path["shared"] / f["last55"],
                "first_fraction": path["first"] / f["last55"],
                "critical_matches_wave": f["last"] == f["last55"],
                "first": split_effect(b, "first55"),
                "finish": split_effect(b, "last55"),
            }
        )
    axes = [
        copy_effect(b["arms"]["F"]["cross"])
        for b in rows
        if b["load"] in ("copy_4", "copy_8", "copy_16")
    ]

    def aggregate(group, k):
        cols = list(zip(*(a[group][k] for a in axes), strict=True))
        return {
            "medians": list(map(median, cols)),
            "positive": [sum(x > 0 for x in col) for col in cols],
        }

    cross = {
        group: {k: aggregate(group, k) for k in axes[0][group]} for group in axes[0]
    }
    meter = {}
    for arm in "PFD":
        for key in ("first", "last", "elapsed"):
            ratios = []
            for b in rows:
                r = b["arms"]
                ratios.append(2 * r[arm][key] / (r["A"][key] + r["X"][key]) - 1)
            meter[f"{arm}.{key}"] = {
                "median": median(ratios),
                "range": [min(ratios), max(ratios)],
                "slower": sum(x > 0 for x in ratios),
            }
    return {
        "effects": effects,
        "quality": errors_by_task(rows),
        "copy_descriptive_only": cross,
        "output_length_effect_identified": False,
        "copy_columns": ["first_ns", "last_ns", "after_first_ns", "tokens"],
        "meter_vs_control_mean": meter,
        "forecasts": {
            "split_delays_all": all(s["first"]["positive"] for s in effects),
            "all_above_gap": all(s["first"]["above_gap"] for s in effects),
            "shared_decode_majority": all(s["shared_fraction"] > 0.5 for s in effects),
        },
        "repeated_profiles": True,
        "http_equivalent": False,
        **plan.DENY,
    }


def decide(cpu, diagnosis, transfer, gpu, queue, impact):
    evidence = {
        "cpu": cpu,
        "diagnosis": diagnosis,
        "transfer": transfer,
        "gpu": gpu,
        "queue": queue,
        "impact": impact,
    }
    need(
        not any(doc[k] for doc in evidence.values() for k in plan.DENY)
        and not gpu["cause_proven"]
        and not any(doc["rank_change"] for doc in (queue, gpu, transfer)),
        "unsafe evidence",
    )
    need(encode(diagnosis) == encode(analyze(cpu)), "stale diagnosis")
    errors = []
    if all(
        impact[k]["only_55_insufficient_overall"] == impact[k]["attempts"]
        for k in ("main", "separate")
    ):
        errors.append("changing_55_clocks_alone_cannot_rescue_archived_attempts")
    if cpu["correct"] != cpu["answers"]:
        errors.append("reference_errors_retained")
    if diagnosis["quality"]["copy"]["errors"]:
        errors.append("invalid_digit_copy_instrument")
    if cpu["token_drift"]:
        errors.append("dispatch_token_drift")
    for k, v in diagnosis["forecasts"].items():
        if not v:
            errors.append(k + "_unconfirmed")
    if not queue["further_research"]:
        errors.append("depth_does_not_transfer")
    for length in ("31", "26"):
        key = "latency55"
        main = gpu["main"][length]["effects_ms"][key]["device_median"]
        ext = gpu["separate"][length]
        if not ext["pairs"]:
            errors.append(length + "_no_external_support")
        elif main * ext["effects_ms"][key]["device_median"] <= 0:
            errors.append(length + "_sign_change")
        if (
            abs(main)
            <= gpu["main"]["same"]["effects_ms"][key]["median_abs_within_device"]
        ):
            errors.append(length + "_inside_control_variation")
    if not transfer["evaluation"]["comparable"]:
        errors.append("invalid_transfer")
    test = transfer["evaluation"]
    if test["comparable"]:
        if test["regret"]["transfer"] >= min(
            test["regret"][k]
            for k in ("random", "grid", "coordinate_31", "coordinate_26")
        ):
            errors.append("no_strict_search_advantage")
        if any(
            s["transfer"]["mae"] >= s["flat"]["mae"]
            for s in test["forecast_errors"].values()
        ):
            errors.append("unstable_prediction_error")
    if transfer["sign_flips"]:
        errors.append("cost_sign_change")
    # Neither a retrospective association nor an offline replay authorizes a trial.
    return {
        "inputs": {k: sha(encode(v)) for k, v in evidence.items()},
        "warnings": errors,
        "change_ranker": False,
        "change_watcher": False,
        "repeat_allowed": False,
        "require_fresh_qualification": True,
        "quality_preflight_required": bool(diagnosis["quality"]["copy"]["errors"]),
        "required_replay": [
            "mixed_16",
            "mixed_55_26",
            "copy_1",
            "copy_aggregate",
            "copy_2",
            "copy_4",
            "copy_8",
            "copy_16",
        ],
        "next_diagnostic": "isolate_output_drift"
        if cpu["token_drift"]
        else "trace_first_wave_request_identity_and_ready_time",
        "prohibited_features": ["target_length", "future_arrivals", "completion_order"],
        "exclude_observations": False,
        "generalization_established": False,
        **plan.DENY,
    }
