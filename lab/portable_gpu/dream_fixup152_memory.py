"""Retain the source-level check without transferring a timing or a release."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_cache148_memory as prior
from . import dream_consumer150 as native
from . import dream_fixup151 as study
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "fd290c383600decbdcdc8d597d61c0495176cb5d563598faf84af82ffc449e8e"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    "reference.json": prior.INPUTS["reference.json"],
    "groups147.json": prior.PINS["groups147.json"],
}
PINS = {
    "pre149.md": "fa916ac658131367a4b0a6735d15e5d5f11ff8c6168f8d9d79b28b2aefc93cb0",
    "pre151.md": "b0b827020198df901929904c2a2325009568c27fb776371c17a5d56057fa82f6",
    "backlog149.md": "0430dd7122cc576efa1ad4ba0ec3806a29ef48483cab6b4001ad9d8d4a464478",
    "lesson148.json": "998c010d7429f3fcb68694638162969ab67b8533bf7b6a1c65e2373cfda0e0cf",
    "native150.json": "670a9b8ba28b974b2f9e6fa22355533e9f5bb136daafe08c888c5d98c2348d3c",
    "routes150.txt": "330c87efd7b28bf9b077c977b223e532bfb8f1498a5b325f25989eaae56adbb6",
    "account151.json": "70eabb8bd8ebb0b662371bf2a39b7c1c2a257d1bec478798f2d3530d0c9db385",
    "proportionality151.json": "0ea7a739cadedbebdac0b5da0bc7de5be91ab985de36788055cf02945a261781",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson148.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    prior_windows = source.PARSE(raw["groups147.json"])
    receipt = source.PARSE(raw["native150.json"])
    wrapper = Path(__file__).with_name("dream_fixup150.cpp")
    need(
        not wrapper.is_symlink()
        and receipt["wrapper"] == sha(wrapper.read_bytes())
        and receipt["descriptors"]["header"] == study.f.header.shape.DESCRIPTORS
        and receipt["files"] == native.PINS
        and receipt["flags"] == native.FLAGS
        and receipt["descriptors"]["q8"] == 311
        and not receipt["device"]
        and not receipt["model"]
        and receipt["input"] == sha(study.f.schedule())
        and receipt["result"] == sha(raw["routes150.txt"]),
        "unverified witness",
    )
    geometry = study.replay(raw["routes150.txt"])
    data = source.PARSE(raw["account151.json"])
    rows = data["rows"]
    check = {(r["label"], r["marker"]): r for r in prior_windows["rows"] if r["prompt"]}
    need(len(check) == len(rows), "wrong prefill count")
    for row in rows:
        prev = check.pop((row["label"], row["marker"]))
        need(
            row["width"] == prev["prompt"]
            and row["span_ns"] == sum(prev["ns"].values())
            and sum(v["matrix_ns"] for v in row["times"].values()) == prev["ns"]["q8"]
            and sum(v["fix_ns"] for v in row["times"].values()) == prev["ns"]["fix8"],
            "different marker",
        )
    need(
        data["geometry"] == geometry
        and data["reference"] == sha(raw["reference.json"])
        and data["profile"]
        == study.cov.PROFILE
        == prior_windows["profile"]
        == parent["archive"]["profile"]
        and data["previous"] == sha(encode(prior_windows))
        and data["next"] == "pause"
        and not any(data[k] for k in p.plan.DENY)
        and data["gain"] is data["service_transfer"] is None
        and not data["device_counters"]
        and all(data[k] == v for k, v in study.reduce_rows(rows, geometry).items()),
        "incomplete accounting",
    )
    errors = study.proportionality(rows, geometry)
    need(
        errors == source.PARSE(raw["proportionality151.json"]), "different calibration"
    )
    return receipt, data, errors


def diagnose(reports):
    receipt, data, errors = reports
    pairs = data["widths"]["110"]
    scope = data["geometry"]["by_width"]
    pair_work = scope["110"]["work"]
    empty = sum(
        v["work"]["empty"] * data["widths"][n]["windows"] for n, v in scope.items()
    )
    small = pairs["classes"]["8/128/1/4"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["account151.json"],
        "level": "pinned_source_simulation_plus_retrospective_device_observation",
        "hypothesis": "a_whole_dense_reduction_might_be_empty",
        "under_assumptions": "no_empty_calls" if not empty else "possible_empty_calls",
        "empty_calls": empty,
        "calls": sum(v["recorded"]["calls"] for v in data["widths"].values()),
        "assumptions": [
            "stock_ampere_q8",
            "single_sample_channel",
            "last_shared_ffn_cropped",
            "adjacent_converter",
        ],
        "model": study.cov.routes.paired_watch.MODEL_SHA256,
        "device": "RTX A6000",
        "header": receipt["descriptors"],
        "source": receipt["files"],
        "host": receipt["program"],
        "scope": "integer_control_flow_and_synthetic_outputs_only",
        "profile": data["profile"],
        "pair55": pairs,
        "each_pair_work": pair_work,
        "seeds": data["pair_by_seed"],
        "narrow_class_entire_fixup_fraction": small["fix_ns"]
        / pairs["recorded"]["span_ns"],
        "retrospective_proportionality": errors,
        "device_execution": False,
        "avoid_inference": "a_block_with_no_valid_output_does_not_make_its_entire_launch_redundant",
        "unknown": [
            "physical_memory_traffic",
            "device_tensor_ids",
            "profiler_loss",
            "ttft_effect",
        ],
        "training_labels": 0,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "verify_loss_accounting_and_independent_device_identity_before_further_timing",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "cache148_memory",
        "fixup149",
        "consumer150",
        "fixup151",
        "fixup152_memory",
        "expert_shape",
        "cost119",
        "coverage134",
        "reap115",
        "inner105_sandbox",
    )
    scope["lab/portable_gpu/dream_fixup150.cpp"] = source.PARSE(raw["native150.json"])[
        "wrapper"
    ]
    with p.locked(store) as db:
        parent = p.plan.record(db, "cache148_lesson")
        proof = p.plan.record(db, "cache148_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("fixup152_evidence", "fixup152_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "fixup152_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "fixup152_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["account151.json"] and encode(identity) == encode(INPUTS),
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
