"""Post-hoc necessary conditions under frozen other clocks, never relaxation.

If a measured candidate loses on k distinct metrics, a hypothetical change
that can move only k-1 cannot fix it, even with unlimited improvement. One
real code change could move several metrics together. This does not identify
the number of kernels, causes, or interventions required.
"""

from itertools import combinations
from math import isfinite

from ironmule._experience_store import encode, sha

from . import dream_utility_memory as memory

p, need = memory.p, memory.need
inputs = memory.review.inputs
DIRECT = inputs.mirror.METRICS
HTTP = inputs.http.margin.METRICS[:-2]
PARENT = "b3b4f9d5495ac6b8b80466e6d1c6340743a805e8c211cf4c603eca768e499260"
PROPOSAL = "f772188dc48407b3bb73076637aebe9bfa3bf0db5f519e10aa6fc873897440bb"


def gaps(rows, metrics):
    need(
        len(rows) == 2 and all(set(r) == set(metrics) for r in rows),
        "incomplete orders",
    )
    required = {}
    for k in metrics:
        high = k.endswith("output_tps")
        for row in rows:
            a, b, c = row[k]
            need(
                all(
                    type(v) in (float, int) and isfinite(v) and v > 0 for v in (a, b, c)
                ),
                "bad clock",
            )
            target = max(a, c) if high else min(a, c)
            # Exact comparisons on original units, no rounded ratio as a gate.
            if b < target if high else b > target:
                required[k] = max(required.get(k, 0.0), abs(b - target) / b)
    return required


def direct(block):
    rows = [
        dict(
            zip(
                DIRECT,
                zip(block["open"], candidate, block["close"], strict=True),
                strict=True,
            )
        )
        for candidate in (block["first"], block["reverse"])
    ]
    return gaps(rows, DIRECT)


def bound(panels, metrics):
    need(
        panels
        and all(
            panel and all(set(g) <= set(metrics) for g in panel) for panel in panels
        ),
        "repair space",
    )
    options = []
    for size in range(3):
        for move in combinations(metrics, size):
            eligible = [
                [i for i, g in enumerate(panel) if set(g) <= set(move)]
                for panel in panels
            ]
            options.append(
                {
                    "metrics": list(move),
                    "panels": sum(map(bool, eligible)),
                    "settings": sum(map(len, eligible)),
                }
            )
    minimal = []
    for panel in panels:
        n = min(map(len, panel))
        minimal.append(
            {
                "n": n,
                "settings": [
                    {"index": i, "changes": g}
                    for i, g in enumerate(panel)
                    if len(g) == n
                ],
            }
        )
    return {"minimum": minimal, "options": options}


def calculate(data):
    cards = data["cards"]
    need(len(cards) == 8, "card count")
    memory.review.model.validate(cards)
    blocks = [b for c in cards[4:] for b in c]
    panels = [
        [
            direct({**b, "first": x, "reverse": y})
            for x, y in zip(b["first"], b["reverse"], strict=True)
        ]
        for b in blocks
    ]
    history = inputs.http.history()["main"]
    by_trial = {t["trial"]: t for r in history for t in r["attempts"]}
    attempts = [by_trial[d["trial"]] for d in data["http"][12:]]
    need(
        len(attempts) == 12 and len({t["trial"] for t in attempts}) == 12,
        "incomplete vetoes",
    )
    service = []
    for t in attempts:
        need(
            t["status"] == "veto"
            and tuple(r["order"] for r in t["rounds"]) == inputs.http.margin.ORDERS
            and all(r["mixed_tps_gated"] for r in t["rounds"]),
            "unpaired service",
        )
        service.append(
            [gaps([{k: r["values"][k] for k in HTTP} for r in t["rounds"]], HTTP)]
        )
    return {
        "direct": bound(panels, DIRECT),
        "http": bound(service, HTTP),
        "held_blocks": 12,
        "assume_other_metrics_frozen": True,
        "post_hoc": True,
        "causal_proof": False,
        "training_eligible": False,
        **p.plan.DENY,
    }


def verify(folder):
    inputs._pinned(folder / "bounds-proposal.md", PROPOSAL)
    blobs = memory.files(folder)
    return calculate(inputs.history._json(blobs["data.json"]))


def remember(store, folder):
    with p.locked(store) as db:
        memory.parent(db)
        branch, lesson, proof, claim = [
            p.plan.record(db, "utility_" + k)
            for k in ("branch", "lesson", "evidence", "claim")
        ]
        need(
            sha(encode(branch["payload"])) == PARENT
            and lesson["payload"]["retire"]
            and branch["dependencies"] == [x["id"] for x in (lesson, proof, claim)]
            and branch["payload"]["lesson"] == sha(encode(lesson["payload"]))
            and encode(claim["payload"]) == encode(memory.fixed()),
            "unbound learning outcome",
        )
        proposal = inputs._pinned(folder / "bounds-proposal.md", PROPOSAL)
        blobs = memory.files(folder)
        need(
            all(db.read_artifact(proof["id"], k) == v for k, v in blobs.items()),
            "changed input",
        )
        report = db.read_artifact(proof["id"], "report.json")
        need(
            sha(report) == proof["payload"]["report"]
            and sha(report.rstrip(b"\n")) == lesson["payload"]["report"],
            "changed proof",
        )
        result = calculate(inputs.history._json(blobs["data.json"]))
        raw = encode(result) + b"\n"
        payload = {
            "parent": PARENT,
            "proposal": PROPOSAL,
            "result": sha(raw),
            "counts": {
                k: [r["n"] for r in result[k]["minimum"]] for k in ("direct", "http")
            },
            "post_hoc": True,
            "do_not_refit": True,
            "causal_proof": False,
            **p.plan.DENY,
        }
        p.plan.save(
            db,
            "utility_bounds",
            p.scope("utility_bounds", "utility_memory"),
            payload,
            [branch["id"], lesson["id"], proof["id"]],
            {"bounds.json": raw, "bounds-proposal.md": proposal},
        )
        return result, payload
