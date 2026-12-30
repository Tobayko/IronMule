"""Which queue conditions should be held fixed in the next isolated ablation?"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_stream_study as study

p, need = study.p, study.need
PARENT = "a00e52d81de759e3628a38e74b2931cbd480e969e697dcf8125240f83837b0ab"


def stratum(w):
    # Observed arrivals and admissions only. Never feed an outcome to a plan.
    keys = w["arrival"]
    index = {k: i for i, k in enumerate(t.key for t in p.tasks(w["seed"], w["case"]))}
    return tuple(
        (index[k], w["kinds"][k], w["takes"][k], w["jobs"][k]["batch"]) for k in keys
    )


def split(waves):
    conditions = {}
    for w in waves:
        key = (w["seed"], w["case"], stratum(w))
        conditions.setdefault(key, []).append(w["arm"])
    return [
        {"seed": s, "case": c, "admission": [list(x) for x in pattern], "arms": arms}
        for (s, c, pattern), arms in sorted(conditions.items())
    ]


def endpoints(waves):
    result = []
    for w in waves:
        clients = w["clients"]
        if w["case"].startswith("copy"):
            continue

        def size(key, items=clients):
            return items[key]["prompt"]

        for field in ("first", "done"):
            a, b = w["arrival"]
            need(clients[a][field] != clients[b][field], "tied end")
            result.append(
                {
                    "seed": w["seed"],
                    "endpoint": field,
                    "arrival": size(a),
                    "initial": size(w["route"][0][2][0]),
                    "actual": size(
                        min(clients, key=lambda k, f=field, j=clients: j[k][f])
                    ),
                }
            )
    return result


def error(rows, method):
    choices = {
        "fifo": lambda r: r["arrival"],
        "short": lambda r: 26,
        "long": lambda r: 55,
    }
    return sum(choices[method](r) != r["actual"] for r in rows)


def holdout(samples, seed, endpoint):
    # A retrospective sanity check on two historical seeds. One CPU and
    # repeated prompt text, so neither a new device nor a blind test.
    (other,) = [s for s in p.http.SEEDS if s != seed]
    train = [r for r in samples if r["seed"] == other and r["endpoint"] == endpoint]
    held = [r for r in samples if r["seed"] == seed and r["endpoint"] == endpoint]
    need(len(train) == len(held) == 8, "seed coverage")
    rules = ["fifo", "short", "long"]
    method = min(rules, key=lambda m: error(train, m))
    return {
        "seed": seed,
        "endpoint": endpoint,
        "chosen": method,
        "mistakes": {m: error(held, m) for m in rules},
        "n": len(held),
    }


def analyze(report, raw):
    need(
        sha(encode(report["decision"])) == PARENT
        and report["decision"]["next"] == "stabilize_input_order_and_admission"
        and sha(encode(raw) + b"\n") == study.PINS["http"],
        "unbound dispatch",
    )
    waves = raw["waves"]
    need(
        encode(study.assess(raw, study.read("serial"), study.read("inputs")))
        == encode(report),
        "changed analysis",
    )
    cells = split(waves)
    samples = endpoints(waves)
    short = [
        j
        for panel in report["panels"]
        for j in panel["full"]["jobs"].values()
        if j["prompt"] == 26
    ]
    share = [j["admitted_peer_ns"] / j["first_ns"] for j in short]
    paired = sum(
        w["counts"]["calls"] == 1 for w in waves if w["case"].startswith("copy")
    )
    before = all(not any(w["takes"].values()) and w["batches"] == 1 for w in waves)
    route_misses = sum(
        len({encode(w["route"]) for w in waves[i : i + 4]}) != 1
        for i in range(0, len(waves), 4)
    )
    return {
        "post_hoc": True,
        "overlap_proves_cause": False,
        "admission_cells": cells,
        "before_first_native": before,
        "native_differences": route_misses,
        "joint_copies": paired,
        "short_arrived_first": sum(
            r["arrival"] == 26 for r in samples if r["endpoint"] == "first"
        ),
        "long_processed_first": sum(
            r["initial"] == 55 for r in samples if r["endpoint"] == "first"
        ),
        "held_out": [
            holdout(samples, seed, field)
            for seed in p.http.SEEDS
            for field in ("first", "done")
        ],
        "arrival_by_order": dict(
            Counter(
                w["case"]
                for w in waves
                if w["clients"][w["arrival"][0]]["prompt"] == 26
            )
        ),
        "peer_share": [min(share), median(share), max(share)],
        "proposal": {
            "target": "matched_worker_admission",
            "boundaries": ["initial", "first_poll"],
            "pairs": len(cells),
            "bind": ["arrival", "kinds", "takes", "batch", "tokens", "slots"],
            "allow_live_scheduling": False,
            "limit": 1,
        }
        if before
        else None,
        "new_gpu": False,
        "change_service": False,
        **p.plan.DENY,
    }


def remember(store):
    with p.locked(store) as db:
        parent = p.plan.record(db, "stream_decision")
        evidence = p.plan.record(db, "stream_evidence")
        need(
            parent and evidence and parent["dependencies"] == [evidence["id"]],
            "missing verified trial",
        )
        report = study.replay()
        need(
            parent["payload"] == report["decision"]
            and evidence["payload"] == report["evidence"]
            and db.read_artifact(parent["id"], "panels.json")
            == encode(report["panels"]) + b"\n"
            and sha(db.read_artifact(evidence["id"], "http.json"))
            == study.PINS["http"],
            "wrong memory",
        )
        payload = analyze(report, study.read("http"))
        p.plan.save(
            db,
            "stream_lesson",
            {**study.audit(), **p.scope("stream_lesson")},
            payload,
            [parent["id"], evidence["id"]],
        )
        return payload


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    opt = cli.parse_args()
    print(encode(remember(opt.store)).decode())
