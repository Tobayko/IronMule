"""Estimate the control gap without seeing a candidate or the test device."""

from collections import defaultdict
from math import isfinite
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_noise_archive as archive

need = archive.need
ORDERS = tuple(",".join(order) for order in archive.paired_watch.ORDERS)
METRICS = tuple(
    f"{k}.{m}" for k in (*archive.LOADS, "mixed") for m in archive.METRICS
) + ("55.ttft_ms", "26.ttft_ms")
METHODS = ("by_event", "by_family", "pooled", "zero")


def margin(a, x):
    need(
        all(type(v) in (float, int) and isfinite(v) and v > 0 for v in (a, x)),
        "invalid controls",
    )
    return abs(a - x) / (a + x)


def parent_view(row):
    """Project A/AA only. The first legacy series lacks mixed throughput."""
    out = []
    for r in row["rounds"]:
        values = {}
        for arm in ("A", "AA"):
            for load in archive.LOADS:
                for key in archive.METRICS:
                    values.setdefault(f"{load}.{key}", []).append(
                        r["performance"][load][key][arm]
                    )
            for key in archive.METRICS:
                if key in r["mixed"][arm]:
                    values.setdefault("mixed." + key, []).append(r["mixed"][arm][key])
            for w, x in zip(("55", "26"), r["tail_55_26_ttft_ms"][arm], strict=True):
                values.setdefault(w + ".ttft_ms", []).append(x)
        out.append((r["order"], {k: margin(*v) for k, v in values.items()}))
    return {"device": row["device"], "rows": out}


def child_view(row):
    """Do not train this distribution on B clocks, verdicts or origin controls."""
    values = []
    for attempt in row["attempts"]:
        for r in attempt["rounds"]:
            values.append(
                (r["order"], {k: margin(a, x) for k, (a, _, x) in r["values"].items()})
            )
    return {"device": row["device"], "rows": values}


def fit(train, held_devices):
    """Median of card medians, independently per order. A card votes once."""
    groups = defaultdict(list)
    for study in train:
        need(study["device"] not in held_devices, "device overlap")
        groups[study["device"]].extend(study["rows"])
    need(len(groups) > 1, "insufficient training devices")
    estimates = {}
    for order in ORDERS:
        votes = defaultdict(list)
        for rows in groups.values():
            events = defaultdict(list)
            for o, values in rows:
                if order != o:
                    continue
                for key, v in values.items():
                    events[key].append(v)
                    events["*." + key.split(".")[1]].append(v)
                    events["*"].append(v)
            need(
                events and set(METRICS) - events.keys() <= {"mixed.output_tps"},
                "missing metric",
            )
            for key, v in events.items():
                votes[key].append(median(v))
        estimates[order] = {
            k: {
                "by_event": median(votes[k]),
                "by_family": median(votes["*." + k.split(".")[1]]),
                "pooled": median(votes["*"]),
                "zero": 0.0,
            }
            for k in METRICS
        }
    return {
        "devices": len(groups),
        "inputs": sha(encode(train)),
        "estimates": estimates,
    }


def score(forecast, held):
    errors = {o: {m: [] for m in METHODS} for o in ORDERS}
    events = defaultdict(list)
    for study in held:
        for order, values in study["rows"]:
            need(set(values) == set(METRICS), "test coverage")
            for k, y in values.items():
                predictions = forecast["estimates"][order][k]
                events[k].append(y)
                for m in METHODS:
                    errors[order][m].append(abs(y - predictions[m]))
    return {
        "per_order": {
            o: {k: fmean(v) for k, v in rows.items()} for o, rows in errors.items()
        },
        "mae": {
            m: fmean(fmean(group[m]) for group in errors.values()) for m in METHODS
        },
        "observed_median": {k: median(v) for k, v in events.items()},
    }


def evaluate(train, held):
    devices = {r["device"] for r in held}
    forecast = fit(train, devices)
    return {"forecast": forecast, "scores": score(forecast, held)}


def parent_test(rows):
    (test,) = [r for r in rows if r["bundle"] == archive.LAST]
    train = [parent_view(r) for r in rows if r["device"] != test["device"]]
    need(len(train) == 20 and len(rows) == 21, "historical G1 split")
    held = [parent_view(test)]
    report = evaluate(train, held)
    need(report["forecast"]["devices"] == 17, "original training cards")
    report["omitting_one_card"] = [
        evaluate([r for r in train if r["device"] != card], held)["scores"]["mae"]
        for card in sorted({r["device"] for r in train})
    ]
    report["one_card_only"] = True
    return report


def transfer(main, separate):
    """Gate one transfer model on training cards only. Report external failures too."""
    train = list(map(child_view, main))
    cards = sorted({s["device"] for s in train})
    folds = []
    for card in cards:
        training = [s for s in train if s["device"] != card]
        held = [s for s in train if s["device"] == card]
        fold = evaluate(training, held)
        folds.append(
            {
                "training": fold["forecast"]["inputs"],
                "studies": len(held),
                "mae": fold["scores"]["mae"],
            }
        )

    def mean_error(values):
        return {model: fmean(v["mae"][model] for v in values) for model in METHODS}

    def beats_others(errors):
        return errors["by_event"] < min(v for k, v in errors.items() if k != "by_event")

    accept = beats_others(mean_error(folds)) and all(
        beats_others(mean_error(folds[:i] + folds[i + 1 :])) for i in range(len(folds))
    )
    frozen = fit(train, set())
    external = list(map(child_view, separate))
    other = {s["device"] for s in external}
    need(
        len(other) == len(external) == 2 and not other.intersection(cards),
        "external overlap",
    )
    checks = [score(frozen, [s]) for s in external]
    retained = accept and all(beats_others(s["mae"]) for s in checks)
    return {
        "folds": folds,
        "training_mae": mean_error(folds),
        "stable_training_advantage": accept,
        "frozen": frozen,
        "external": checks,
        "use_for_diagnosis_only": retained,
        "change_gates": False,
    }
