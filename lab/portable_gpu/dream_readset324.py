"""Verify the frozen public API trial and reproduce its comparisons offline."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_driver322_memory as study
from .dream_match import need

ORDERS = [["A", "B", "AA"], ["B", "A", "AA"]]
OLD_DIGEST = "82c97fb946df26a6d36a3cd43d57dd078fa604e0f6a909282b61c6968dec5dac"


def score(trial, previous):
    need(
        trial["schema"] == "readset/2"
        and trial["database_sha256"] == OLD_DIGEST
        and trial["cpu_only"] is trial["full_content_match"] is True
        and trial["service"] is False
        and trial["entries"] == 349
        and trial["artifacts"] == 1232
        and previous["blobs"] == study.PINS | study.INPUTS,
        "foreign test",
    )
    first = study.prior.PINS | study.prior.INPUTS
    second = study.PINS | study.INPUTS
    needs = [
        (study.NAME, second, list(second)),
        (study.NAME, second, list(study.INPUTS)),
        (study.prior.NAME, first, sorted(first, reverse=True)),
    ]
    for task, (kind, record, names) in zip(trial["tasks"], needs, strict=True):
        need(
            task["kind"] == "cold." + kind + "_evidence"
            and task["order"] == names
            and task["k"] == len(set(names)) == len(names)
            and task["identity"] == sha(encode(record))
            and type(task["volume"]) is int
            and task["volume"] > 0,
            "artifact membership",
        )
    tasks = [
        (rep, k, order)
        for rep in range(3)
        for k in ([71, 22, 61] if rep == 1 else [61, 22, 71])
        for order in ORDERS
    ]
    rows = {22: [], 61: [], 71: []}
    for actual, (rep, k, order) in zip(trial["records"], tasks, strict=True):
        need(
            encode([actual["r"], actual["k"], actual["order"]])
            == encode([rep, k, order]),
            "wrong schedule",
        )
        need([r[0] for r in actual["times"]] == order, "wrong control order")
        need(
            all(
                len(r) == 3 and all(type(n) is int and n > 0 for n in r[1:])
                for r in actual["times"]
            ),
            "invalid time",
        )
        rows[k].append({r[0]: r[1:] for r in actual["times"]})
    out = {}
    for k, data in rows.items():
        out[str(k)] = {}
        for i, clock in enumerate(("wall", "cpu")):
            controls = [r[c][i] for r in data for c in ("A", "AA")]
            batched = [r["B"][i] for r in data]
            before, after = map(median, (controls, batched))
            ratios = [min(r["A"][i], r["AA"][i]) / r["B"][i] for r in data]
            out[str(k)][clock] = {
                "n": len(data),
                "wins": sum(x > 1 for x in ratios),
                "control_ns": before,
                "batch_ns": after,
                "ratio_of_medians": before / after,
                "smallest_ratio": min(ratios),
                "total_ns": sum(controls) + sum(batched),
            }
    return {
        "results": out,
        "peak_kib": trial["peak_kib"],
        "use_for_group_recall": all(
            c["wins"] == c["n"] == 6 for task in out.values() for c in task.values()
        ),
        "single_change": False,
        "activate": False,
        "g2": False,
    }
