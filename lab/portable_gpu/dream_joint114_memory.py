"""Authenticated link from chronological measurements to a compact-panel decision."""

from ironmule._experience_store import encode, sha

from . import dream_joint114_build as build
from . import dream_joint114_check as gate
from . import dream_order104_study as source
from . import dream_tail113_memory as prior
from .dream_match import need

p = prior.p
PARENT = "506c4c2cc992b9854cde9549226fca7a913357203cc6704be0d350069f2cf480"
PINS = prior.PINS | {
    "lesson113.json": "bce3376bbe071ab515dd6cb9cb5498004b8539f115b8ae5eee1ce108b6e6bb38",
    "pre114.md": "f177a13744bae52069f39d132f2364d14cfbcf27d68448b14a5a9de82d8cd82b",
    "backlog114.md": "c0c052ccc49f405847f89b91f7e49520d05b6ccab1d3f73bf8c367e61fa62d2a",
    "independent114.py": "922ec378e94b2a6354c835ebd8d12dc37bcc75bfb4c099835c316584d9582262",
    "layout114.json": "555cd316e0082cc44703ad96247dfe01f09afafdb2d0a38be021ce011bfaab72",
    "panel114.cpp": "1ea0e76ee137b6836a46d57c6c450140a555102ac5a5eba4fd56a062ea9139b9",
    "dense0.json": "001ddf4d13dcd200eca0e44bee3abb61c902ae2a6e095b6465d5718e5a47a823",
    "dense1.json": "55a5324e0288aaa228f60c76fc34ff7ec08ff65d4f31613b4d3b751e7b284b65",
    "joint114_claim.json": "7d9a3171c8d5e9dd6054b5e290ffb569c8575196f2b5e8857029e9a6a2da0426",
    "stock114.json": "82eb678de29291e1642b2549ad9a8f626fefa7216fe681d8ebc680e6936131d5",
    "checked114.json": "3c653b50eaa3eeee1c9da29c5f6830f4582e4b64720228401dc8b63901f43c05",
    "exact114.json": "6ee687887edad5137c3a7e1124d4bf46a45fff771eaa0a5d4687d2744045a587",
    "timed114.json": "fb25748cdde0c6a0b35e178cefcd9425e106580ce201540575be77d873e117ff",
    "summary114.json": "71770f7e69769fff4727608f203043dbb44bb9077e044869e3a838456602ec59",
}


def read(folder):
    return {k: source.pinned(folder / k, digest, 8 << 20) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound study")
    d = prior.reconcile({k: files[k] for k in prior.PINS})
    d.update(
        {
            k[:-5]: source.PARSE(v)
            for k, v in files.items()
            if k not in prior.PINS and k.endswith(".json")
        }
    )
    parent = prior.diagnose(d)
    claim = d["joint114_claim"]
    prior.baseline.validate_scope(claim)
    request = {
        "cases": gate.CASES,
        "max_trials": 1,
        "observe": "isolate_dense",
        "forecast": "compact",
        "modes": gate.SCHEDULE,
    }
    need(
        encode(parent) == encode(d["lesson113"])
        and sha(encode(parent)) == PARENT == claim["prior"]
        and parent["next"] == request["observe"]
        and claim["max_trials"] == 1
        and encode(claim["request"]) == encode(request)
        and all(PINS[k] == v for k, v in claim["files"].items()),
        "unsupported study",
    )
    layout = d["layout114"]
    generated = build.gen.plan(d["summary113"], layout["isa"], layout["l1"])
    need(
        encode(generated) == encode(layout)
        and build.gen.emit(generated) == files["panel114.cpp"],
        "changed kernel",
    )
    for mode, img in enumerate((gate.SAN, gate.RELEASE)):
        doc = d["dense" + str(mode)]
        need(
            doc["objects"] == build.parent.native.OBJ_HASH
            and doc["binary"] == img
            and doc["source"] == d["dense0"]["source"]
            and doc["repack"] == build.parent.OBJECTS[mode == 0]
            and doc["cpp"] == PINS["panel114.cpp"]
            and doc["sanitizer"] == (mode == 0),
            "build",
        )
    old = {x["prompt"] for row in d["stock113"]["records"] for x in row["inputs"]}
    stock = d["stock114"]
    need(
        not old.intersection(
            x["prompt"] for row in stock["records"] for x in row["inputs"]
        ),
        "repeated inputs",
    )
    identity = d["stock113"]["identity"]
    for s in ("stock", "checked", "exact"):
        gate.validate(d[s + "114"], s, identity, None if s == "stock" else stock)
    summary = gate.assess(d["timed114"], identity, stock)
    need(encode(summary) == encode(d["summary114"]), "changed ablation")
    return d


def diagnose(d):
    summary = d["summary114"]
    rejected = summary["next"] == "retire_layout"
    # If the largest family cannot improve reliably, try an independent
    # interaction of already measured components. Never transfer their wins.
    ranked = sorted(
        d["lesson113"]["fractions"], key=d["lesson113"]["fractions"].get, reverse=True
    )
    step = (
        "holdout_joint"
        if not rejected
        else "head_interaction"
        if ranked[1] == "head"
        else "pause"
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(d["timed114"]["identity"])),
        "trial": PINS["timed114.json"],
        "program": PINS["panel114.cpp"],
        "diagnosis": PINS["summary114.json"],
        "forecast": "compact",
        "hits": summary["forecast_hits"],
        "comparisons": len(summary["relative_advantage"]),
        "arms": summary["arms"],
        "rejected": rejected,
        "scope": "fourth_projection_cpu",
        "peak_kib": max(d[k + "114"]["rss_kib"] for k in gate.SCHEDULE),
        "compile_ns": sum(d[k]["compile_ns"] for k in ("dense0", "dense1")),
        "next": step,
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
        "joint114_memory",
        "joint114_worker",
        "joint114_check",
        "joint114_codegen",
        "joint114_build",
        "tail113_memory",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "tail113_lesson")
        claim = p.plan.record(db, "joint114_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and claim["scope"] == data["joint114_claim"]["scope"]
            and encode(claim["payload"]) == encode(data["joint114_claim"]),
            "missing registration",
        )
        links = [claim["id"], parent["id"]]
        tip = claim
        for key in ("joint114_evidence", "joint114_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db,
            "joint114_evidence",
            scope,
            {"pins": PINS, **p.plan.DENY},
            links,
            {k: v for k, v in raw.items() if k not in prior.PINS},
        )
        p.plan.save(db, "joint114_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["timed114.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["timed114.json"])["identity"]),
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
