"""Retain the offline checks separately from controller training and device evidence."""

from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_backend129 as build
from . import dream_bias131 as bias
from . import dream_image129 as image
from . import dream_route130 as guard
from . import dream_sim131 as synthetic
from .dream_match import need

prior = build.prior
p = prior.p
source = prior.source
PARENT = "7ae8989c80383801f95f82d2f776fa0b4fb06595f692dbc7618420f0dd08fd69"
EXTERNAL = prior.EXTERNAL
INPUTS = build.INPUTS | prior.INPUTS
PINS = {
    "pre129.md": "94a23555e48a1755e176f33e3c864b31760a18762522d5e4dbdfe6a96dd5805f",
    "packplan.md": "fe2864d9ecbd51220aaed900a0b2aa101ab45ca7dee85ad22c3742a58bb861ee",
    "pack129.json": "7240ab648036aaa14728178caafa847106f78b39769b4d6469a39e53527b1a76",
    "backlog129.md": "85f9cba59e9e9963d00453c332ca45b9b14abc9535f79029e8c6310b83aac250",
    "lesson128.json": "05ed0f030e93669b3f5badb2e9f430d76387c13d2a2b00b881d3d0e21bab46cd",
    "link129.json": "12f76687c0d74ab5f28444f1abcd30121da3a7d92b80b9e0ba8b46426ead2f9d",
    "load130.json": "3bf246db71bac646344f5854447a1ca50d0197d91fdc8e4a110f4788a2abe8df",
    "padded130.json": "ff9ccadcbfafe22735f4c0f91c6e66c3a61d08c396a80b20f906e212079c0d17",
    "simulation131.json": "459823be08e5b12cb088394903865c1e444a86f6fe9949902d1f32b26acd990e",
    "offline.py": "be96190d47009f6c258741fe900e65c4098d3209074cd8e8ceae2dc5d6bf09a2",
    "fault.log": "9cfcf91238fbbe0530469ee534d56d31929c1051941104909768f2a2f7a700f1",
    "core.log": "98b2c4ea1f4e548f3314e3e4cbefa2208d96a86c31807824bd5ef9eb31c86cef",
    "segments.log": "aa7c6a0a4c0f653dbefb60c7f77f11ba1ed0ba157472bab85041962d2049037f",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson128.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    _, stage, _ = build.check_inputs({k: raw[k] for k in build.INPUTS})
    linked = source.PARSE(raw["link129.json"])
    load = source.PARSE(raw["load130.json"])
    pad = source.PARSE(raw["padded130.json"])
    sim = source.PARSE(raw["simulation131.json"])
    check = linked["inspection"]
    packaging = source.PARSE(raw["pack129.json"])
    need(
        packaging["objects"] == linked["objects"]
        and len(set(packaging["raw"])) == 150
        and packaging["sizes"][1] < packaging["sizes"][0]
        and packaging["threshold"] == image.SIZE
        and not packaging["device_execution"]
        and packaging["images"]
        and all(DIGEST.fullmatch(k) for k in packaging["images"].values())
        and {
            str(i)
            for i, (before, after) in enumerate(
                zip(packaging["raw"], packaging["objects"], strict=True)
            )
            if before != after
        }
        == packaging["images"].keys(),
        "changed packaging",
    )

    need(
        linked["build"] == build.INPUTS["staged.json"]
        and linked["dependency_pins"] == build.LINK_INPUTS
        and len(linked["objects"]) == len(set(linked["objects"])) == 150
        and all(DIGEST.fullmatch(k) for k in linked["objects"])
        and len(stage["units"]) == 150
        and check["slots"] == list(range(39))
        and load["functions"] == check["exports"] == build.EXPORTS
        and load["same_mapping"]
        and load["backend"] == linked["image"]
        and load["reader"] == sha(Path(guard.registry.__file__).read_bytes())
        and load["foreign_rejected"]
        and load["driver_stub"]
        and linked["driver_stub"]
        and not load["ggml_registration_called"]
        and not linked["graph_build"]
        and not any(obj["device_execution"] for obj in (linked, load, pad, sim)),
        "incomplete offline binding",
    )
    data, expected, cases = guard.padded_test()
    need(
        sha(data) == pad["data"]
        and sha(expected) == pad["actual"]
        and len(expected) == pad["bytes"]
        and pad["cases"] == cases
        and pad["pitch"] == guard.PITCH
        and pad["isolated"]
        and pad["source"] == sha(prior.DRIVER.read_bytes()),
        "padded transport changed",
    )
    ref = build.wire.routes._reference(raw["reference.json"])["waves"]
    markers = sum(int(f["prompt"] > 0) for r in ref.values() for f in r["full_shapes"])
    need(
        sim["kind"] == "simulation"
        and sim["protocol"] == bias.protocol()
        and sim["reference"] == build.wire.routes.REFERENCE
        and sim["waves"] == len(ref)
        and sim["passes"] == len(ref) * len(bias.SCHEDULE)
        and sim["pitch"] == guard.PITCH
        and sim["comparisons"] == sim["detected"] == markers * 4
        and sim["injected_ns"] == synthetic.DELAY
        and sim["training_labels"] == 0
        and sim["next"] == "pause"
        and not sim["launch_authorized"]
        and not sim["performance_evidence"],
        "changed diagnostic",
    )
    return linked, load, pad, sim


def diagnose(reports):
    linked, load, pad, sim = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation131.json"],
        "hypothesis": "synchronization_and_copy_can_obscure_mapper_effects",
        "alternatives": [
            "clock_state",
            "profiler_loss",
            "kernel_variation",
            "routing_order",
        ],
        "counterexperiment": "compare_disarmed_controls_with_both_orders_and_outer_copy_clocks",
        "required": "new_independent_device_evidence_with_sufficient_funding_and_validated_capture",
        "level": "hypothesis",
        "offline_backend": linked["image"],
        "abi_count": len(load["functions"]),
        "driver_stub": True,
        "padded_cases": sum(v["slots"] for v in pad["cases"]),
        "simulated": sim,
        "training_labels": 0,
        "device_execution": False,
        "forecast_rejected": True,
        "measurement_qualified": False,
        "cause_confirmed": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "capture128_memory",
        "backend129",
        "image129",
        "route130",
        "bias131",
        "sim131",
        "backend132_memory",
        "inner105_sandbox",
        "reap115",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "capture128_lesson")
        proof = p.plan.record(db, "capture128_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and db.read_artifact(proof["id"], "reference.json") == raw["reference.json"]
            and db.read_artifact(proof["id"], "steps125.json") == raw["steps125.json"]
            and source.PARSE(db.read_artifact(proof["id"], "host126.json"))["binary"]
            == source.PARSE(raw["padded130.json"])["host"],
            "missing previous study",
        )
        tip = parent
        for key in ("backend132_evidence", "backend132_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "backend132_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "backend132_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation131.json"] and encode(identity) == encode(INPUTS),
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
