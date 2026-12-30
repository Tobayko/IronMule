"""Remember a negative transfer result. An offline review cannot reopen the search."""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_audit120_memory as prior
from . import dream_broadcast124 as witness
from . import dream_domain123 as domain
from .dream_match import need

p = prior.p
geom = witness.geometry
model = domain.model
source = prior.source
PARENT = "2e4cd407ffb99575a81e039a53af142a3fa2022ef66cff8340a358933e469058"
PINS = {
    "pre121.md": "3cf50e965431a5a6e52a1e30347a3c7acabbe19eb3acfa461dc78fad04935437",
    "backlog121.md": "3de3a7716006475a89791a1e40649160f7cb77ef31c1c366196cf8a5da87ae7e",
    "pre123.md": "6fc985b2b6edf82706d9fd04d84cd60317900dd3f00642bde1084e1d6dc15693",
    "pre124.md": "4e44ca38a7e3e2cedd1461c3f9a37d55096117036d5d1030bf40f29d375b33ab",
    "lesson120.json": "7cc5f0eb19c252c2a85522b0c674d2802caf065c5865e258eba7adb73219dba0",
    "shape121.json": "bfe52aa31cdc56409197c6a427c06795eafae95d87a3b0c54b8e139e9be29c75",
    "frozen122.json": "a5f21ef3f67d7dc7bc4e8f30a4201e36e5f87a42940b325168c8069f5f6d6c21",
    "score122.json": "429e08920511237f6edab8be2ebc621399be71d9e8f9e67d366d34e670de8ae2",
    "domain123.json": "7a99d98e17a85f6b624b0f94888904140acb89bfbc330d0da5e8826be1654a5a",
    "devices123.json": "a4461339bc3d43ff27405f852aa131fd7a4d673f4694a4c61d9bef00a98e634f",
    "broadcast124.json": "f11f9c9af6e546e14fbdb3707bb30bec630d53371f5b7e340aa35ba3b262fbdb",
}
INPUTS = {
    **geom.CPU,
    "profile.zip": domain.CAPTURE,
    "panels122.z": "a608fbdd94e632a14e71758dbc69d4e1bbe6faf8ea3eb62935b94016aad95346",
}
EXTERNAL = prior.EXTERNAL


def read(folder, device=None):
    raw = {
        k: source.pinned(folder / k, v)
        for k, v in (PINS | INPUTS).items()
        if k != "profile.zip"
    }
    if device is None:
        raw["profile.zip"] = source.pinned(
            folder / "profile.zip", domain.CAPTURE, 4 << 20
        )
    else:
        bundle = source.pinned(device, EXTERNAL, 8 << 20)
        with ZipFile(BytesIO(bundle)) as z:
            raw["profile.zip"] = z.read("profile.zip")
        need(sha(raw["profile.zip"]) == domain.CAPTURE, "mismatched capture")
    return raw


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson120.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["rejected_for_target"] is True,
        "missing pause",
    )
    cpu = {k: raw[k] for k in geom.CPU}
    stream = raw["panels122.z"]
    frozen = model.freeze(model.training(model.read(stream)))
    summary = model.score(stream, frozen)
    devices = source.PARSE(raw["devices123.json"])
    need(
        devices["devices"] == summary["distinct_device_ids"] == 10
        and devices["overlap"] is False
        and not devices["architecture_transfer"],
        "device scope",
    )
    reports = {
        "shape121": geom.audit(cpu),
        "frozen122": frozen,
        "score122": summary,
        "domain123": domain.compare(raw["profile.zip"], stream),
        "broadcast124": witness.audit(cpu),
    }
    for k, data in reports.items():
        need(encode(data) + b"\n" == raw[k + ".json"], "changed analysis")
        if k != "frozen122":
            need(
                data["next"] == "pause" and not any(data[key] for key in p.plan.DENY),
                "diagnostic granted authority",
            )
    return reports


def diagnose(reports):
    shape = reports["shape121"]
    clocks = reports["domain123"]["groups"]
    score = reports["score122"]
    broadcast = reports["broadcast124"]
    outside = Counter(row["support"]["status"] for row in shape["observations"])
    unsupported = any(not row["support"]["eligible"] for row in shape["observations"])
    markers = Counter()
    for entry in clocks.values():
        markers.update(entry["markers"])
    errors = {arm: score["arms"][arm]["widths"]["110"] for arm in ("A", "AA")}
    need(
        not score["research_pass"] and unsupported and broadcast["ordered"] == 0,
        "unexpected transfer",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["frozen122.json"],
        "train": list(domain.panel.TRAIN),
        "held": list(domain.panel.TEST),
        "inputs": INPUTS,
        "predicted": reports["frozen122"]["predictions"]["110"],
        "target_error": errors,
        "control_veto": {m: score["arms"][m]["veto"] for m in errors},
        "support": dict(outside),
        "overlap": dict(markers),
        "stable_legacy": broadcast["ordered"],
        "validated_histograms": len(broadcast["synthetic"]),
        "hypothesis": "more_active_tiles_and_experts_predict_relative_control_time",
        "alternatives": [
            "fixed_pattern_order",
            "different_gpu_clocks",
            "missing_actual_routes",
        ],
        "counterexperiment": "hold_token_and_rank_fixed_under_expert_relabelling",
        "required": "new_verified_device_mapping_with_matched_clocks_and_balanced_pattern_orders",
        "level": "observation",
        "retrospective": True,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "service_transfer": None,
        "measurement_qualified": False,
        "advisory_only": True,
        "next": "pause",
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "audit120_memory",
        "domain124_memory",
        "broadcast124",
        "domain123",
        "estimate122",
        "panel122",
        "shape121",
        "expert110_check",
        "cost119",
        "spacing118",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "audit120_lesson")
        proof = p.plan.record(db, "audit120_evidence")
        cpu = p.plan.record(db, "expert110_evidence")
        need(
            parent
            and proof
            and cpu
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(cpu["id"], k) == raw[k] for k in geom.CPU),
            "missing previous study",
        )
        tip = parent
        for key in ("domain124_evidence", "domain124_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"], cpu["id"]]
        evidence = p.plan.save(
            db,
            "domain124_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            {k: raw[k] for k in PINS},
        )
        p.plan.save(db, "domain124_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["frozen122.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
