"""One private CPU study. Keep quantitative misses, interaction bounds and vetoes."""

from ironmule._experience_store import encode, sha

from . import dream_factor115_build as build
from . import dream_factor115_check as gate
from . import dream_joint114_memory as prior
from . import dream_order104_study as source
from .dream_match import need

p = prior.p
PARENT = "11644a003b0b7ba4f07460b1d93cf0cca74eb97cf8e0639f6de1f21f80ba606e"
PINS = {
    "lesson114.json": "670b5c5443ab3613e3f9c211fb0dee4ae3040571cdb226714508ab0bd1ad0d0d",
    "pre115.md": "029db49cbd6f630fcc807e6bab5b7569c8c093cae79f61ceb735e65221d10506",
    "backlog115.md": "75bdddbbf43079c3622762eb7ba219bb2c2b2ce2c7c16013cb2e58add508bfea",
    "independent115.py": "2935b883e6b01d9ca4f66cde678da3f54afc3cf5f79e522f9da70cef6ccc452b",
    "failure115.json": "ce60dfaefe926af26f6d064c3187bbb97e3b630c512e7582d83c7584d1b7e539",
    "head115.json": "c2b31ca502642c456997d37eab6405e2c00be3a9bac1a6ec2f4d9626d40b6220",
    "image0.json": "e52fc07c7ac8c634f2adc5d578945289c652bd2f345c021bd733907c0939cfc4",
    "image1.json": "c75bb895b709809dd8e35694a8eebc35dbffa229fa5d681ce48fb241bcc390d7",
    "stock115.json": "2bf88527380e6f13350f42593fdb72f6d054944462212b333b753671a0a10ab1",
    "checked115.json": "99fe193b59bb8f1f611b75411470856a867e9bc3a7658d13ea6c7f56285938f4",
    "exact115.json": "94970a1deca0bb93ef7681419d26d6a8290cc35a4c7634ffa369e9b29da62cac",
    "timed115.json": "03382e13a02f80d3c89d470cb63f24c4e24fbebbfe1f4f18b46f6e10d4fb09e8",
    "summary115.json": "a1d53e1218c521977dcbcbde28b613290df69500f8064096ae835a7d0f101b73",
    "factor115_claim.json": "80d7dfdb5216f21a4aca7fb249c7fbe14f0e098c9351048ec20174d9b4c1b8da",
    "forecast-plan.md": "5693ad3989aa1daedab572f6528a9e515b05a26b2d745ffc0da2a43e52c41789",
}


def read(folder):
    return {k: source.pinned(folder / k, digest, 8 << 20) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound study")
    d = {k[:-5]: source.PARSE(v) for k, v in files.items() if k.endswith(".json")}
    claim = d["factor115_claim"]
    prior.prior.baseline.validate_scope(claim)
    parent = d["lesson114"]
    request = {
        "cases": gate.CASES,
        "max_trials": 1,
        "observe": "head_interaction",
        "forecast": "11_first",
        "modes": gate.SCHEDULE,
        "slots": gate.SLOTS,
    }
    expected = {
        k: v
        for k, v in PINS.items()
        if k
        in (
            "lesson114.json",
            "pre115.md",
            "backlog115.md",
            "independent115.py",
            "failure115.json",
            "head115.json",
            "image0.json",
            "image1.json",
        )
    }
    need(
        sha(encode(parent)) == PARENT == claim["prior"]
        and parent["next"] == request["observe"]
        and claim["max_trials"] == 1
        and encode(claim["request"]) == encode(request)
        and expected == claim["files"],
        "unsupported study",
    )
    need(sha(build.head.gen.emit(d["head115"])) == build.HEAD, "changed head")
    for mode, img in enumerate((gate.SAN, gate.RELEASE)):
        doc = d["image" + str(mode)]
        need(
            doc["objects"] == build.head.native.OBJ_HASH
            and doc["binary"] == img
            and doc["source"] == d["image0"]["source"]
            and doc["repack"] == build.experts.OBJECTS[mode == 0]
            and doc["cpp"] == build.HEAD
            and doc["sanitizer"] == (mode == 0),
            "build",
        )
    need(d["image1"]["plain"] == build.PLAIN, "changed plain objects")
    stock = d["stock115"]
    identity = stock["identity"]
    need(identity["blocks"] == 4 and not identity["gpu"], "unexpected model")
    for s in ("stock", "checked", "exact"):
        gate.validate(d[s + "115"], s, identity, None if s == "stock" else stock)
    summary = gate.assess(d["timed115"], identity, stock)
    need(encode(summary) == encode(d["summary115"]), "changed ablation")
    return d


def diagnose(d):
    summary = d["summary115"]
    return {
        "prior": PARENT,
        "identity": sha(encode(d["timed115"]["identity"])),
        "trial": PINS["timed115.json"],
        "program": PINS["image1.json"],
        "diagnosis": PINS["summary115.json"],
        "forecast": "11_first",
        "hits": summary["forecast_hits"],
        "comparisons": len(summary["contrasts"]),
        "arms": summary["summary"],
        "drift": summary["drift"],
        "signs": summary["common_sign"],
        "rejected": summary["next"] != "fresh_holdout",
        "scope": "two_request_cpu_excerpt",
        "peak_kib": max(d[k + "115"]["rss_kib"] for k in gate.SCHEDULE),
        "sanitizer_compile_ns": d["image0"]["compile_ns"],
        "plain_link_ns": d["image1"]["link_ns"],
        "build_failure": PINS["failure115.json"],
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
        "factor115_memory",
        "factor115_worker",
        "factor115_check",
        "factor115_build",
        "reap115",
        "joint114_memory",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "joint114_lesson")
        claim = p.plan.record(db, "factor115_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and claim["scope"] == data["factor115_claim"]["scope"]
            and encode(claim["payload"]) == encode(data["factor115_claim"]),
            "missing registration",
        )
        links = [claim["id"], parent["id"]]
        tip = claim
        for key in ("factor115_evidence", "factor115_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db, "factor115_evidence", scope, {"pins": PINS, **p.plan.DENY}, links, raw
        )
        p.plan.save(db, "factor115_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["timed115.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["timed115.json"])["identity"]),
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
