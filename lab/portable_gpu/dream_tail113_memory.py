"""One private CPU diagnostic can inform a new study. It never grants deployment."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_expert110_memory as baseline
from . import dream_order104_study as source
from . import dream_tail113_build as build
from . import dream_tail113_check as graph
from .dream_match import need

p = baseline.p
PARENT = "aa4c7c8f72fb27bfa79b9acef3b5bad7c43d33f8554968be9f9fc4806015f66d"
PINS = {
    "graph0.json": "7d747feb8ca73e391c4e41b71f3d344a5a390dd6a36ac3bdc6f1efc83572cd2f",
    "graph1.json": "cce027ef18927a9f7de9428289e261d1a27bfa089234003a80b1067dd317efb7",
    "lesson112.json": "080ea8a69c5649e30a84523199c54a7a0309e4a9d1d6af4a330bde9411b36d90",
    "pre.md": "5c478c6c8a099263cc80edaad886b28944469e0368cf58836887adba8eba3fc1",
    "backlog113.md": "eff0b0370104a54d3d7fbce66b2aaceb0f7c9e440f44e9be894594653ccf3bad",
    "independent113.py": "6920c47a7c163d89525b2c3a1bede4437ee6d81e20d330b2ace99d1aa97e8d5d",
    "stock113.json": "3cb2678b60d0822cd9e70452943eaf4b6cb8b4e3d296f1a1d99682644cb9f337",
    "checked113.json": "c3c6c0fabdbb90212ea14fc2aa1cb88fe1f9fd99dff489b2aecdeedda9252e7c",
    "overhead113.json": "05b4feae23b824a237add4a1cdd13f16e158bff84074605b83c4f43980ea4bf2",
    "profile113.json": "5ab9dc194deb4dfcfa422d26eebd67ee2eb20826689e36451d03a4a0f385599c",
    "summary113.json": "5213b691cb9bf13004a6f354a94581b0ba60629b3e947da34b22ad3bdc842984",
    "tail113_claim.json": "4b78aea5efc36d567683247f3ecc1e009bd6a6fffe1b3784ddd8b703f9950a84",
}


def read(folder):
    return {k: source.pinned(folder / k, digest, 8 << 20) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound study")
    d = {k[:-5]: source.PARSE(v) for k, v in files.items() if k.endswith(".json")}
    claim = d["tail113_claim"]
    baseline.validate_scope(claim)
    parent = d["lesson112"]
    expected = {
        "cases": graph.CASES,
        "max_trials": 1,
        "observe": "profile_residual",
        "interval": "tail",
        "forecast": "head",
        "modes": graph.MODES,
    }
    need(
        sha(encode(parent)) == PARENT == claim["prior"]
        and parent["next"] == expected["observe"]
        and parent["interval"] == "tail"
        and claim["max_trials"] == 1
        and encode(claim["request"]) == encode(expected)
        and all(PINS[k] == v for k, v in claim["files"].items()),
        "unsupported probe",
    )
    for mode, img in enumerate((graph.SAN, graph.RELEASE)):
        doc = d["graph" + str(mode)]
        need(
            doc["objects"] == build.native.OBJ_HASH
            and doc["binary"] == img
            and doc["source"] == d["graph0"]["source"]
            and doc["repack"] == build.OBJECTS[mode == 0]
            and doc["sanitizer"] == (mode == 0),
            "build",
        )
    panels = {s: d[s + "113"] for s in graph.MODES}
    identity = panels["stock"]["identity"]
    original = {
        **identity,
        "native": {**identity["native"], "libggml-cpu": graph.pair.op.RELEASE},
    }
    need(sha(encode(original)) == parent["identity"], "foreign platform")
    result = graph.assess(panels, identity)
    need(encode(result) == encode(d["summary113"]), "changed diagnosis")
    return d


def diagnose(d):
    summary = d["summary113"]
    family = summary["largest"]
    drifts = [b / min(a, c) - 1 for a, b, c in summary["observer_ns"]]
    return {
        "prior": PARENT,
        "identity": sha(encode(d["profile113"]["identity"])),
        "trial": PINS["profile113.json"],
        "program": d["graph1"]["source"],
        "diagnosis": PINS["summary113.json"],
        "forecast": "head",
        "forecast_correct": family == "head",
        "largest": family,
        "fractions": summary["shares"],
        "halve_fraction": summary["halve_fraction"],
        "observer_median": median(drifts),
        "observer_max": max(drifts),
        "strict_pairs": summary["strict_pairs"],
        "contrasts": len(summary["contrasts"]),
        "peak_kib": max(d[k + "113"]["rss_kib"] for k in graph.MODES),
        "scope": "four_block_prefill_tail",
        "next": summary["next"],
        "level": "observation",
        "cause_confirmed": False,
        "service_transfer": None,
        "usd": 0,
        "advisory_only": True,
        "measurement_qualified": False,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    data = reconcile(raw)
    summary = diagnose(data)
    scope = p.scope(
        "tail113_memory",
        "tail113_worker",
        "tail113_build",
        "tail113_check",
        "expert112_memory",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "expert112_lesson")
        claim = p.plan.record(db, "tail113_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and claim["scope"] == data["tail113_claim"]["scope"]
            and encode(claim["payload"]) == encode(data["tail113_claim"]),
            "missing registration",
        )
        links = [claim["id"], parent["id"]]
        tip = claim
        for key in ("tail113_evidence", "tail113_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db, "tail113_evidence", scope, {"pins": PINS, **p.plan.DENY}, links, raw
        )
        p.plan.save(db, "tail113_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["profile113.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["profile113.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": int(tip["next"] != "pause"),
        **p.plan.DENY,
    }
