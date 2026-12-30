"""A single held-out host mutation panel with an immutable selection policy."""

import json

from ironmule._experience_store import encode, sha

from . import dream_dispatch_learning as learn
from . import dream_tile_transfer as prior
from .dream_match import need

p = prior.p
PINS = {
    "forecast.md": "97ef1cdd7b0c6ec849ed03e1681cf42895f2ee2bdbd6f4a0bd5ebb4c8c4e1309",
    "challenge.py": "35f9872739f76f9f01654454aa74e353b4e0a56cc3594c644f28061990b851b5",
    "guard_probe.py": "765c5a00c8f25426552b8e9318492d693347919bbeedbe31ca43e124ebbb10f1",
    "guard.log": "258ef6660c9b78d05b171063b814f95fe929b6fa8b4018d54ee3b83a9a0a5dbd",
    "host.json": "2230d9c15becec056b22f6fde88874c4522e88bfdd28ac879486ab9d6f35647b",
    "build.json": "4ff4eb92f5968e92c8166385276ea73c2fdad3abcddd69f87ffefb54a643802c",
    "simulator.json": "f57db75f5082b220ad1307ff6ce091e06c829872bdd8bc0800332fe53cdbb2ed",
    "training.json": "cfb59e57c3fb4d691e735fa1cfd6ea059cd241c87156b022e5d65ce8810cf1ce",
}


def files(folder):
    return {
        k: learn.trace.memory.study.memory.read(folder / k, h) for k, h in PINS.items()
    }


def parent(db):
    records = [
        p.plan.record(db, "tile_" + n)
        for n in ("branch", "lesson", "evidence", "claim")
    ]
    need(all(records), "missing prior")
    edge, lesson, proof, claim = records
    deps, pred = prior.predict.proposal(db)
    need(
        edge["dependencies"] == [r["id"] for r in records[1:]]
        and lesson["dependencies"] == [proof["id"], claim["id"], *deps]
        and proof["dependencies"] == [claim["id"], *deps]
        and claim["dependencies"] == deps
        and pred == claim["payload"]["forecast"],
        "unlinked prior",
    )
    decision = prior.assess(*(r["payload"] for r in records))
    need(
        decision["selection"] is None
        and not decision["next"]["execute"]
        and not decision["next"]["allow_payment"],
        "unexpected transfer",
    )
    return [v["id"] for v in records], db.read_artifact(proof["id"], "reader.json")


def controls(protocol, reader):
    records = json.loads(protocol["simulator.json"])
    need(len(records) == 8, "missing simulator")
    frames = {i: learn.trace.fixture(reader, i) for i in (0, 5)}
    results = {}
    for mode in learn.trace.code.MODES:
        for i in (0, 5):
            item = records[len(results)]
            blob = learn.trace.expected(
                mode, frames[i], learn.trace.challenge(i)
            ).tobytes()
            need(
                item["mode"] == mode
                and item["pair"] == i
                and item["bytes"] == len(blob)
                and item["trace"] == sha(blob),
                "trace mismatch",
            )
            results[mode, i] = blob
    training = learn.outcomes(results["async8", 0], learn.train(results["async8", 0]))
    forecast = learn.fit(training)
    need(
        encode({"training": training, "forecast": forecast}) + b"\n"
        == protocol["training.json"],
        "different training",
    )
    return forecast, results["async8", 5]


def plan(forecast):
    return {
        "scope": p.scope(
            "tile_memory",
            "tile_review",
            "tile_branch",
            "tile_transfer",
            "dispatch_codegen",
            "dispatch_build",
            "dispatch_host",
            "dispatch_trace",
            "dispatch_learning",
            "dispatch_plan",
        ),
        "parent": prior.PARENT,
        "protocol": PINS,
        "forecast": forecast,
        "detectors": list(learn.trace.CHANNELS),
        "max_cases": 12,
        "checks_per_case": 2,
        "host_simulation": True,
        "timing_eligible": False,
        "service_change": False,
        **p.plan.DENY,
    }


def claim(store, folder):
    protocol = files(folder)
    with p.locked(store) as db:
        deps, reader = parent(db)
        need(not p.plan.record(db, "dispatch_claim"), "consumed panel")
        forecast, _ = controls(protocol, reader)
        fixed = plan(forecast)
        p.claim(db, "dispatch_claim", fixed["scope"], fixed, deps)
        with (folder / "plan.json").open("xb") as f:
            f.write(encode(fixed) + b"\n")
    return fixed
