"""Learn what evidence was lost without labeling any simulated timing as real."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_observe208_memory as prior
from . import dream_origin210 as build
from . import dream_origin211 as origin
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
PARENT = "75929f4f0cc4762b1a0eacb09fc66331acd8e8f6ef372250acbf8e64db3aaed3"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "acquisition207.json",
        "reference.json",
        "device173.json",
        "source201.json",
        "ranks201.bin",
    )
}
PINS = {
    "pre209.md": "10ec37b303341a01fa366d901feb64f7a225a33c81e6fe113b91a9afcd85e927",
    "lesson208.json": "19853b3fd6024c5a6c0c3869328c47aa727b7df3fa77619cea7296c7c20e2983",
    "sdk209-plan.json": "f7b14e2348e7bd635f09f568771d6f0d53cbe328796933f8ebd4496540e3fa75",
    "sdk209-receipt.json": "bd60de5b302175726716098b8d5a2c62b7249d132095d7ce22fec339c23f788d",
    "abi209.txt": "794f28d1809fbb142ed639f8b48e96b4ff0ef877c5b8099359d4d79fad2c8313",
    "wire210-plan.json": "1283248e50e58437a3a38fb0471c645bec3ea36bfb2f77031ac09c2ab0514eca",
    "wire210-receipt.json": "0179ada379cd30050c29f2992114c1203562bbd7b48db7a56a6462e804963b47",
    "wire210.z": "124a01b97564e6bd38b9e7f9648a2c0cbe929b3e4480d90a0ff73b2a6c4eeddc",
    "control210.json": "31aa18d594bac2d285ce69ceb01272a5a6e1dca4e9b7c6b50ab8874041f79c4b",
    "trial211.json": "a41a8f51ffce42923d8d14a279317d7f41b40a72a59aba940b104bc31d0ac2c6",
    "rebuild210.json": "253e468dc670b9589b932c8ad8b1a2601d1c684015989c80e2f5a03e09e75b14",
    "failures210.json": "87960a8307dc62aae6154ceea723350deaa07c7f729048a7e9538c7a54ead86c",
}
OTHER = {
    "lab/portable_gpu/dream_origin209.cpp": "7addd1f10569ed00e580cfdf834cf85dede4aa24525c97e467ac7de7c54feb93",
    "lab/portable_gpu/dream_origin210.cpp": "326329de35e5c6aba79923abf93c57a953385adf1ad0c61969a67e802255600c",
    "lab/portable_gpu/dream_origin210.hpp": "557153424f53ed4de2b01d08dcbfab698da55bcee3d3993ec0461d5c102d1dc5",
    "tests/engine/test_dream_origin209.py": "43ce9a523fd123a36e8f9ba9db3761f20a22f93f7a33fa8a074631df5ce4d4fe",
    "lab/portable_gpu/dream_loss154.hpp": "6620102a1c82834d351eed58d386f30fc44de87c91b95b03a463321ec12026af",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson208")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_independent_backend_and_trace_attestation_before_live_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["acquisition207.json"],
        "stale diagnosis",
    )
    control = parse("control210")
    trial = parse("trial211")
    rebuilt = parse("rebuild210")
    wire = zlib.decompress(raw["wire210.z"])
    need(
        control["faults"] == 25
        and control["hardware"] is False
        and control["source"] == "constructed"
        and control["version"] == 26
        and len(wire) == control["bytes"]
        and sha(wire) == control["digest"]
        and not parse("failures210")["stale_outputs_used"],
        "invalid experiment",
    )
    for tag, digest in build.PLANS.items():
        plan = parse(tag + "-plan")
        result = parse(tag + "-receipt")
        stages = result["stages"]
        expected = sha(raw["abi209.txt"] if tag == "sdk209" else wire)
        need(
            PINS[tag + "-plan.json"] == digest
            and plan["kit"] == build.sdk.SDK
            and all(
                OTHER["lab/portable_gpu/" + k] == v for k, v in plan["inputs"].items()
            )
            and not result["device_execution"]
            and not result["model"]
            and sha(encode(plan)) == result["plan"]
            and len(stages) == 4
            and all(
                s["step"] == i
                and s["status"] == 0
                and s["children"] == [0]
                and s["ns"] > 0
                and s["stderr"] == sha(b"")
                and s["stdout"] == (expected if i == 3 else sha(b""))
                for i, s in enumerate(stages)
            )
            and rebuilt[tag] == [result["image"], expected],
            "different native run",
        )
    abi = raw["abi209.txt"].decode("ascii").splitlines()
    need(
        abi[0] == "abi 26 40 208 24"
        and abi[-2:] == ["exclusive 15 -1", "end 12"]
        and abi[-7:-2]
        == [
            "next 0 0 39 0",
            "next 1 0 5 24",
            "next 2 0 4 64",
            "next 3 0 10 104",
            "next 4 12 -1 -1",
        ],
        "different SDK",
    )
    for (domain, cb), name in origin.NAMES.items():
        need(
            any(row.split("_v", 1)[0] == f"name {domain} {cb} 0 {name}" for row in abi),
            "wrong callback",
        )
    need(
        trial["roles"] == list(origin.reader.steps)
        and trial["comparisons"] == 4
        and trial["simulation"]
        and trial["totals"]
        == {
            "kernels": 13602,
            "api": 13608,
            "callbacks": 27216,
            "drops": 0,
            "reads": 134,
        }
        and not any(
            trial[k]
            for k in (
                "event_loss_excluded",
                "training_labels",
                "device_execution_attested",
                "service_qualified",
            )
        ),
        "invalid projection",
    )
    return parent, control, trial


def verify_archives(raw, profile, files):
    prior.prior.verify_origin(raw, files)
    reference = raw["reference.json"]
    need(
        sha(build.vectors(profile, reference))
        == source.PARSE(raw["control210.json"])["vectors"],
        "foreign vectors",
    )
    trial = origin.replay(profile, reference, zlib.decompress(raw["wire210.z"]))
    need(encode(trial) + b"\n" == raw["trial211.json"], "different projection")


def diagnose(reports):
    parent, control, trial = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["trial211.json"],
        "level": "isolated_official_cpu_iteration_constructed_abi_records",
        "hypothesis": "a_projected_trace_is_sufficient_to_prove_activity_origin",
        "observation": "different_absolute_clocks_can_have_byte_identical_projected_traces",
        "totals_simulated": trial["totals"],
        "faults": control["faults"],
        "live_subscription": False,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_lossless_session_or_origin_from_projected_events",
        ],
        "unresolved": parent["unresolved"] + ["live_callback_and_clock_binding"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_exclusive_drained_live_source_and_graph_free_backend_before_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "origin212_memory",
        "origin210",
        "origin211",
        "sdk154",
        "loss153",
        "observe205",
        "observe206",
        "observe207",
        "mirror207",
        "collect207",
        "observe208_memory",
        "support201",
        "position189",
        "matched190",
        "framing194",
        "cohort193",
        "case194",
        "dual181",
        "dual182",
        "dual183",
        "device127",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "observe208_lesson")
        proof = p.plan.record(db, "observe208_evidence")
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
        for key in ("origin212_evidence", "origin212_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "origin212_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "origin212_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["trial211.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
