"""Forward estimates using only archived cold CPU calls and the known layout."""

from ironmule import arrival_forecast as estimator
from ironmule._experience_store import encode, sha

from . import dream_census337_check as history
from . import dream_census339_memory as parent
from . import dream_offset_archive as audit
from .dream_match import need

PRIOR = tuple(
    f"wave336-{stage}-{i}.z"
    for stage in ("stock", "checked", "parent")
    for i in range(len(history.SPLIT))
)
DEVICE = audit.check.identity("timed")
HARDWARE = sha(encode(DEVICE))
ENGINE = sha(
    encode([DEVICE["native"], DEVICE["binding"], DEVICE["model"], "cold_2_prepared"])
)


def examples(raw):
    need(all(sha(raw[k]) == parent.PINS[k] for k in PRIOR), "wrong history")
    data = {
        (stage, i): history.unpack(raw[f"wave336-{stage}-{i}.z"])
        for stage in ("stock", "checked", "parent")
        for i in range(len(history.SPLIT))
    }
    receipt, _, _ = history.qualify(data)
    samples = []
    fingerprints = []
    for i, cases in enumerate(history.SPLIT):
        doc = data["parent", i]
        audit.same(doc["identity"], DEVICE)
        for j, g in zip(cases, doc["groups"], strict=True):
            group = sha(encode(sorted(g["sizes"])))
            fingerprints.extend(x["prompt"] for x in g["inputs"])
            (record,) = g["records"]
            start = record["run"][0]
            order, _ = history.check.layout(g["sizes"])
            for index, c in enumerate(record["calls"]):
                deadline = max(
                    record["first" if c["prefill"] else "finish"][order[s]]
                    for s in c["slots"]
                )
                key = sha(encode([j, index, g["inputs"]]))
                samples.append(
                    [
                        key,
                        group,
                        c["prefill"],
                        c["rows"],
                        len(c["slots"]),
                        deadline - start,
                    ]
                )
                start = deadline
    need(
        len(samples) == 45 and len(set(fingerprints)) == len(fingerprints) == 50,
        "missing samples",
    )
    return receipt, samples, sorted(fingerprints)


def forecast(sizes, first, lag, model):
    order, calls = audit.ledger.audit.layout(sizes, first)
    plans = {
        method: {
            "calls": [],
            "first": [None] * len(sizes),
            "finish": [None] * len(sizes),
            "ahead": [],
            "work": 0,
        }
        for method in estimator.OPTIONS
    }
    for prompt, slots in calls:
        rows = sum(sizes[order[k]] for k in slots) if prompt else len(slots)
        actions = estimator.estimate(model, HARDWARE, ENGINE, prompt, rows, len(slots))
        for method, cost in actions.items():
            seq = plans[method]
            seq["calls"].append(cost)
            seq["work"] += cost
            for k in slots:
                client = order[k]
                ready = 0 if client < first else lag
                need(seq["work"] > ready, "uncovered release")
                seq["first" if prompt else "finish"][client] = seq["work"] - ready
                if prompt:
                    seq["ahead"].append(
                        [client, max(0, seq["work"] - cost - ready) > cost]
                    )
    for seq in plans.values():
        seq["ahead"] = [v for _, v in sorted(seq["ahead"])]
    return plans


def freeze(raw):
    receipt, samples, old = examples(raw)
    model = estimator.fit(samples, HARDWARE, ENGINE)
    targets = [forecast(sizes, n, ms * 10**6, model) for sizes, n, ms, _ in audit.CASES]
    return {
        "model": model,
        "targets": targets,
        "inputs": old,
        "receipt": receipt,
        "samples": samples,
        "scope": "cold_delivery_cost",
        "rights": audit.WRITES,
    }
