"""Join the two CPU audits. Never start, install or authorize a candidate."""

import json

from ironmule import trial_audit as cli
from ironmule._experience_store import encode, sha

from . import dream_coverage596_evidence as rules
from . import dream_coverage598_verify as replay
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

TOOL = "8a8d98301906758bf582f16b3ad5b2182e14cfcd864019e55e4b7631280f1b87"
GUARDS = {"device": False, "grant": False, "service": False}
FAMILIES = ("build", "inspect")


def _episode(p, call):
    need(call["name"] == p.name, "mismatched episode")
    orders = {k: v["selected"] for k, v in call["purchases"].items()}
    first = {
        key: next((j + 1 for j, t in enumerate(order) if p.results[t].passed), None)
        for key, order in orders.items()
    }
    return [p.name, orders], {
        "name": p.name,
        "eligible": sum(v.passed for v in p.results),
        "first_passing_position": first,
    }


def _command(raw, mode, plots, verdict, wall):
    """Tie the portable file all the way back to billed compiler attempts."""
    labels = replay.labels
    study = replay.archive
    need(type(wall) is int and wall > 0, "invalid command duration")
    payload = raw["study598-" + mode + ".json"]
    data, groups = cli._records(payload, sha(payload))
    agent = labels.model(mode)
    source = sha(
        encode(
            {
                "enrollment": sha(raw["panels597.json"]),
                "archive": study.CATALOG,
                "protocol": sha(raw["plan597.md"]),
                "mode": mode,
            }
        )
    )
    target = sha(encode(["SM86", study.first.source.TOOLCHAIN, study.first.RECIPE]))
    same(
        data,
        {
            "schema": cli.SCHEMA,
            "source": source,
            "target": target,
            "domain": labels.schema(mode),
            "setup_ns": labels.COMMON[mode],
            "slot_ns": labels.CAP[mode],
            "features": len(agent.model.p),
            "criteria": len(labels.MARGINS),
            "charge": mode,
            "scale": labels.VALUE,
        },
    )
    series = json.loads(unpack(raw["search598-" + mode + ".z"]))["studies"]
    paths = []
    records = []
    total = 0
    for i, (tag, collection, table) in enumerate(
        zip(study.STUDIES, groups, series, strict=True)
    ):
        samples = plots[tag][mode]
        for p, q in zip(samples, collection, strict=True):
            need(
                p.name == q.name
                and p.fixed_ns == q.setup_ns
                and q.results == p.results,
                "changed price, features or decision",
            )
        if i == 0:
            warmup = sum(len(p.results) for p in samples)
            continue
        for p, call in zip(samples, table["calls"], strict=True):
            order, witness = _episode(p, call)
            total += len(p.results)
            paths.append(order)
            records.append(witness)
    scores = {}
    for key in cli.METHODS:
        item = verdict["policies"][key]
        four = item["four"]
        scores[key] = {
            "area": item["area"],
            "four_slot_hits": four["hit"],
            "attempts_if_hit": four["first_if_hit"],
            "ns_including_misses": four["until_ns"],
            "ns_per_hit": four["ns_per_hit"],
            "ns_to_first_if_hit": four["ns_if_hit"],
            "brier": item["brier"] if key in ("dream", "cold", "recent") else None,
        }
    reply = get(raw, "cli598-" + mode)
    same(
        reply,
        {
            "schema": "ironmule.structural-audit/1",
            "scope": "supplied_structural_screen_only",
            "source": source,
            "target": target,
            "charge": mode,
            "setup_ceiling_ns": labels.COMMON[mode],
            "slot_ceiling_ns": labels.CAP[mode],
            "studies": len(groups),
            "panels": len(records),
            "warmup": warmup,
            "evaluated": total,
            "panels_with_hits": verdict["opportunities"],
            "paths": sha(encode(paths)),
            "comparison": scores,
            "lost": verdict["drops"],
            "episodes": records,
            "better_on_supplied_data": False,
            "next": "pause",
            "adopt": False,
            "service_qualification": False,
            "launch_authorized": False,
            "device_execution": False,
            "g2": False,
            "production_training_labels": 0,
            "ttft": None,
            "throughput": None,
            "input_sha256": sha(payload),
            "stored": False,
        },
    )
    return {
        "record": sha(payload),
        "size": len(payload),
        "cli": sha(raw["cli598-" + mode + ".json"]),
        "wall_ns": wall,
        "matching_order": reply["paths"],
        "state_writes": 0,
        "comparators": len(scores),
    }


def learning(raw):
    result = replay.check(raw)
    same(result, get(raw, "policy598"))
    receipt = get(raw, "checked598")
    observed = {k: receipt[k] for k in ("check_ns", "replay_ns")}
    need(
        all(type(v) is int and v > 0 for v in observed.values()),
        "missing learner clocks",
    )
    same(
        receipt,
        dict(
            work=result["audited"],
            rejected={
                "hit": 468,
                "time": 468,
                "duplicate": 416,
                "oracle": 52,
                "outcome": 52,
                "source": 52,
            },
            method=sha(raw["audit598.py"]),
            scope=sha(raw["dream_coverage598_verify.py"]),
            report=sha(raw["policy598.json"]),
            **observed,
            **GUARDS,
        ),
    )
    command = get(raw, "portable598")
    plots = replay.labels.panels(replay.archive.recover(raw)[0])
    records = {
        mode: _command(
            raw, mode, plots, result["results"][mode], command["paths"][mode]["wall_ns"]
        )
        for mode in FAMILIES
    }
    same(
        command,
        dict(
            paths=records,
            version=cli.SCHEMA,
            tool=TOOL,
            engine=sha(raw["trial_audit.py"]),
            script=sha(raw["portable598.py"]),
            **GUARDS,
        ),
    )
    return {
        "search": result,
        "cli": command,
        "rejected": sum(receipt["rejected"].values()),
    }


def pack(raw):
    proof = rules.pack(raw)
    checks = rules.controls.rejections(raw, proof)
    comparison = learning(raw)
    return {
        "coverage": proof,
        "checks": checks,
        "retrospective": comparison,
        "accuracy": None,
        "ttft": None,
        "usd": 0,
        "adopt": False,
        "g2": False,
        "device_execution": False,
        "learning_advantage": False,
        "new_gpu_actions": 0,
        "next_experiment": proof["next_experiment"],
        **GUARDS,
    }
