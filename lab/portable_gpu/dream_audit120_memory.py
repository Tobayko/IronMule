"""Authenticated, read-only diagnostics under a previously signed pause."""

from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_charge117 as cpu
from . import dream_cost119 as sensitivity
from . import dream_order104_study as source
from . import dream_prefix120 as prediction
from . import dream_residual116_memory as prior
from . import dream_spacing118 as gpu
from .dream_match import need

p = prior.p
PARENT = "e802714a893632b3e0a7473634fb296ec3ee321907d013302c8d183133a86a8a"
PINS = {
    "pre117.md": "3c04e405cfcabf67a0d22ec281d41b8281af6a5c28777deb1f57e05a3284f09d",
    "backlog117.md": "9534b26804ae4ebab14f341ab69cbc7589679c83be2de02154d23ceaa8ddcab2",
    "pre119.md": "f5c03d27e07d92b47ea2f05e98551c5a76776d056907ef35578ea730ee98e76b",
    "pre120.md": "1250b23a1d167d99c16815fe6dc0d171c36b8c6225773d4b0f2c14b04d1e5102",
    "lesson116.json": "e4832430664ec9ec90f51011c3d7cfc5f359f284c3a9b93b4e28484493700d3e",
    "charge117.json": "8308bc297ece35eceefcfb184e28f4d7eb54f290f0748c20fe124ac29379c132",
    "spacing118.json": "92d3b228a1233dcad81a83d3ca74312fa24580a81ca9bb718dd979bf859438f5",
    "cost119.json": "3701c9f92d3dee6263dc02ca402884d9c50afdb79a170b030c3d9480231d0871",
    "prediction120.json": "52acb7413bf392306e4cc9ae0205aeea9bc870838e817d8fdfbd31659361f52d",
}
INPUTS = {
    "profile113.json": cpu.history.archive.PINS["profile113.json"],
    "profile.zip": gpu.CAPTURE,
}
EXTERNAL = "9f843230978c23c853dd6bccaa7f917a9f723b00e2eafac5f4645db9f364693e"


def read(folder, device=None):
    raw = {
        name: source.pinned(folder / name, digest, 4 << 20)
        for name, digest in PINS.items()
    }
    raw["profile113.json"] = source.pinned(
        folder / "profile113.json", INPUTS["profile113.json"], 4 << 20
    )
    if device is None:
        raw["profile.zip"] = source.pinned(folder / "profile.zip", gpu.CAPTURE, 4 << 20)
    else:
        bundle = source.pinned(device, EXTERNAL, 8 << 20)
        with ZipFile(BytesIO(bundle)) as z:
            raw["profile.zip"] = z.read("profile.zip")
        need(sha(raw["profile.zip"]) == gpu.CAPTURE, "changed nested capture")
    return raw


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    lesson = source.PARSE(raw["lesson116.json"])
    need(
        sha(encode(lesson)) == PARENT
        and lesson["next"] == "pause"
        and lesson["unresolved_interval"] == "between_experts",
        "missing pause",
    )
    graph = cpu.audit(raw["profile113.json"], raw["lesson116.json"])
    primary = gpu.audit(raw["profile.zip"])
    costs = sensitivity.audit(raw["profile.zip"], primary)
    forecast = prediction.audit(raw["profile.zip"], costs)
    reports = {
        "charge117": graph,
        "spacing118": primary,
        "cost119": costs,
        "prediction120": forecast,
    }
    for key, report in reports.items():
        need(
            encode(report) + b"\n" == raw[key + ".json"]
            and report["next"] == "pause"
            and not any(report[k] for k in p.plan.DENY),
            "changed diagnostic",
        )
    return reports


def diagnose(data):
    graph = data["charge117"]
    target = data["spacing118"]["all"]
    costs = data["cost119"]
    model = data["prediction120"]
    key_group = model["groups"]["width"]["110"]
    scope = {"cpu": INPUTS["profile113.json"], "gpu": gpu.CAPTURE}
    wrong = [r for r in model["folds"] if r["scores"]["calibrated"]["mistake"]]
    return {
        "prior": PARENT,
        "identity": sha(encode(scope)),
        "trial": PINS["prediction120.json"],
        "profiles": scope,
        "cpu": graph["groups"],
        "reversals": graph["order_reversals"],
        "primary_dense_above_q5": target["dense_above_q5"],
        "marker_count": target["markers"],
        "sensitive_calls": costs["all"]["interior"]["reversed"],
        "forecast": model["overall"],
        "forecast_retained_for_research": model["retained_for_research"],
        "failed_widths": sorted({r["width"] for r in wrong}),
        "misses": len(wrong),
        "target_error": key_group["calibrated"],
        "rejected_for_target": bool(key_group["calibrated"]["mistake"]),
        "level": "observation",
        "retrospective": True,
        "advisory_only": True,
        "service_transfer": None,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "observed_scope": "two_archives",
        "next": "pause",
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "audit120_memory",
        "residual116_memory",
        "residual116_graph",
        "tail113_check",
        "charge117",
        "carry109_gpu",
        "coupled_gpu",
        "spacing118",
        "cost119",
        "prefix120",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "residual116_lesson")
        proof = p.plan.record(db, "residual116_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS,
            "missing previous study",
        )
        tip = parent
        for key in ("audit120_evidence", "audit120_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "audit120_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            {k: raw[k] for k in PINS},
        )
        p.plan.save(db, "audit120_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["prediction120.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": "unseen_shape_validation",
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
