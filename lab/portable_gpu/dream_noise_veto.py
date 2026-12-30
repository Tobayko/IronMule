"""Find necessary repairs without rescoring a historical rejection as a pass."""

from collections import defaultdict
from statistics import fmean

from . import dream_noise_bound as bounds
from . import dream_noise_margin as margin

archive = margin.archive
need = archive.need
COPY = tuple(f"{k}.{m}" for k in archive.LOADS for m in archive.METRICS)
TARGETS = (
    "first16.ttft",
    "first16.latency",
    "2.ttft_p95_ms",
    "2.latency_p95_ms",
    "2.output_tps",
    "4.ttft_p95_ms",
    "4.latency_p95_ms",
    "4.output_tps",
)


def compare(key, triple):
    """-1 worse than both, 0 between, 1 better than both. Record the strict loss too."""
    a, b, x = triple
    margin.margin(a, x)
    margin.margin(a, b)
    sign = 1 if key.endswith(".output_tps") else -1
    deltas = (sign * (b - a), sign * (b - x))
    return {
        "loss": min(deltas) < 0,
        "extreme": int(min(deltas) > 0) - int(max(deltas) < 0),
    }


def classify(period):
    need(set(period["values"]) == set(margin.METRICS), "metric coverage")
    values = {k: compare(k, v) for k, v in period["values"].items()}
    wave = bounds.bound(period)
    copy_fail = [k for k in COPY if values[k]["loss"]]
    return {
        "copy_loss": copy_fail,
        "values": values,
        "wave": wave,
        "untouched_failure": bool(copy_fail) or wave["pair_only_insufficient"],
    }


def target_failures(item):
    """Count only independently necessary regressions beyond both control values."""
    result = {}
    for target in TARGETS:
        if target.startswith("first16"):
            result[target] = item["wave"][target.split(".")[1]]["first_worse_than_both"]
        else:
            result[target] = item["values"][target]["extreme"] < 0
    return result


def events(studies):
    events = []
    for study in studies:
        for record in study["attempts"]:
            rounds = [classify(r) for r in record["rounds"]]
            labels = list(map(target_failures, rounds))
            events.append(
                {
                    "trial": record["trial"],
                    "device": study["device"],
                    "rounds": rounds,
                    "persistent": {k: int(all(r[k] for r in labels)) for k in TARGETS},
                }
            )
    return events


def describe(studies):
    trials = [t for s in studies for t in s["attempts"]]
    evidence = events(studies)
    waves = [p for r in evidence for p in r["rounds"]]
    metrics = {}
    for k in margin.METRICS:
        values = [p["values"][k] for p in waves]
        metrics[k] = {
            "lost": sum(v["loss"] for v in values),
            "worse_than_both": sum(v["extreme"] == -1 for v in values),
            "better_than_both": sum(v["extreme"] == 1 for v in values),
            "worse_both_orders": sum(
                all(p["values"][k]["extreme"] == -1 for p in r["rounds"])
                for r in evidence
            ),
        }
    return {
        "responses_rechecked": 636 * len(trials),
        "attempts": len(trials),
        "periods": len(waves),
        "devices": len({s["device"] for s in studies}),
        "by_metric": metrics,
        "pair_only_insufficient_including_copy": sum(
            any(p["untouched_failure"] for p in r["rounds"]) for r in evidence
        ),
        "copy_blocks_mixed_only": sum(
            any(p["copy_loss"] for p in r["rounds"]) for r in evidence
        ),
        "copy_worse_than_both": sum(
            any(p["values"][k]["extreme"] == -1 for k in COPY for p in r["rounds"])
            for r in evidence
        ),
        "copy_2_or_4_worse_than_both": sum(
            any(
                p["values"][k]["extreme"] == -1
                for k in COPY
                if k.split(".")[0] in ("2", "4")
                for p in r["rounds"]
            )
            for r in evidence
        ),
        "tail_55_faster_26_slower": sum(
            p["values"]["55.ttft_ms"]["extreme"] == 1
            and p["values"]["26.ttft_ms"]["extreme"] == -1
            for p in waves
        ),
        "mixed": bounds.summarize(trials),
    }


def prioritize(rows, forbidden):
    """One vote per card for each veto that recurs in both orders."""
    groups = defaultdict(list)
    for row in rows:
        need(row["device"] not in forbidden, "diagnostic leakage")
        groups[row["device"]].append(row["persistent"])
    need(len(groups) > 1, "too few devices")
    rates = {
        k: fmean(fmean(v[k] for v in vs) for vs in groups.values()) for k in TARGETS
    }
    best = max(rates.values())
    tied = [k for k, v in rates.items() if v == best]
    return {"rates": rates, "target": tied[0] if best > 0 and len(tied) == 1 else None}


def probe(rows, choice):
    """Score only the first mechanism to inspect. No kernel-search interpretation."""
    return {
        "observed": fmean(r["persistent"].get(choice, 0) for r in rows),
        "uniform": fmean(fmean(r["persistent"].values()) for r in rows),
        "fixed_two_client": fmean(r["persistent"]["2.ttft_p95_ms"] for r in rows),
    }


def propose(main, external):
    rows = events(main)
    devices = sorted({r["device"] for r in rows})
    full = prioritize(rows, set())
    folds = []
    for card in devices:
        other = [r for r in rows if r["device"] != card]
        held = [r for r in rows if r["device"] == card]
        selection = prioritize(other, {card})["target"]
        folds.append({"selected": selection, **probe(held, selection)})
    stable = bool(full["target"]) and all(
        f["selected"] == full["target"] for f in folds
    )
    scores = {
        k: fmean(f[k] for f in folds)
        for k in ("observed", "uniform", "fixed_two_client")
    }
    # Commit the latest main-cohort choice before opening the two older external records.
    tests = events(external)
    unseen = sorted({r["device"] for r in tests})
    need(len(unseen) == 2 and not set(unseen).intersection(devices), "separate cards")
    checks = [
        probe([r for r in tests if r["device"] == d], full["target"]) for d in unseen
    ]

    def better(x):
        return x["observed"] > max(x["uniform"], x["fixed_two_client"])

    transferable = stable and better(scores) and all(map(better, checks))
    return {
        "proposal": full,
        "folds": folds,
        "score": scores,
        "external": checks,
        "stable": stable,
        "transferable_diagnosis": transferable,
        "next_measurement": full["target"]
        if transferable
        else "trace_both_waves_and_copy_gates",
        "change_ranker": False,
        "allow_repeat": False,
    }
