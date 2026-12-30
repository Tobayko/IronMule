"""Separate regular, staggered, control and deliberate repetition coverage."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_coverage596_priority as priority
from .dream_match import need
from .dream_pairs494_counters import get, same

KEYS = (
    "layers",
    "assigned",
    "words",
    "ctas",
    "idle",
    "groups",
    "singles",
    "pairs",
    "batches",
    "worker_ns",
)


def coverage(raw, direct, trace, pricing):
    ordered = get(raw, "census588")["panels"][1]
    records = get(raw, "bound591")["records"]
    need(len(ordered) == len(records) == len(pricing) == 159, "missing receipts")
    indexes = priority.indices("expanded", ordered)
    need(
        indexes["target"] + indexes["control"] + indexes["concentration"]
        == list(range(159)),
        "overlap between cohorts",
    )
    per_layer = []
    for i, rec in enumerate(records):
        data = get(raw, f"covered594-{i:03}")
        need(
            data["timing_scope"] == "isolated_cpu_worker"
            and not any(data[k] for k in ("device", "service", "grant"))
            and data["price"] == sha(encode(pricing[i]))
            and data["assignments"]
            == rec["assigned"]
            == 8 * ordered[i]["identity"]["n"]
            and data["commands"] == rec["batches"]
            and data["words"] == rec["assigned"] * 1024,
            "receipt changed scope",
        )
        row = {"worker_ns": data["elapsed_ns"], "words": data["words"], "layers": 1}
        row.update({k: rec[k] for k in KEYS if k not in row})
        per_layer.append(row)
    result = {}
    for cohort, filtered in indexes.items():
        counts = Counter()
        for i in filtered:
            counts.update(per_layer[i])
        result[cohort] = dict(counts)
    whole = result["all"]
    need(
        whole["assigned"] == trace["assignments"] == direct["assignments"]
        and whole["batches"] == trace["workers"]
        and whole["worker_ns"] == trace["worker_ns"]
        and whole["words"] == direct["words"] == trace["words"]
        and whole["ctas"] == 410808,
        "miscounted diagnostic",
    )
    for group, names in [
        ("all", ("target", "control", "concentration")),
        ("target", ("ordinary", "arrival")),
        ("ordinary", ("pairs", "four", "eight", "sixteen")),
        ("arrival", ("later_7", "later_10", "later_2")),
        ("overlap", ("call_13", "call_15", "call_17")),
    ]:
        same(result[group], {k: sum(result[n][k] for n in names) for k in KEYS})
    return result
