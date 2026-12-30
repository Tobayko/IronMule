"""One derived device schedule. Preserve the financial hold and the untested device hypothesis."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_image257_memory as prior
from . import dream_tail262 as audit
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "58235a9501a8fce561064ecd319e3546fb29708d0b87298175a6f5eb2ef27fbb"
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "ranks201.bin",
        "source201.json",
        "directory.bin",
        "reference.json",
        "inventory230.json",
        "profile189.json",
        "device173.json",
        "ggml-license.txt",
        "direct251.py",
        "launch254.txt",
        "attest256.json",
    )
}
PINS = {
    "lesson257.json": "8298ec6cdeb3cf1e988ba336fd9ce4c087606f862ef100e56a19f67c04fcb7c5",
    "pre258.md": "bf12cdb1f3f4ad620339672d9bea1a8a8ae1d1e295a62679583781beab17c2cf",
    "lease258.json": "74f95643312393b6038a86b44d0a034e43b25b97142feccae8ca01e06996a4d0",
    "review258.json": "cd6aae11e0292d8b199216985843b4d32c475a3e74d267c280fbf30af2d4e9e8",
    "pre259.md": "f79aa0d28fbf8102f1b58dfc264b731643635a9de8bfef6b9d38e8bf47455ebb",
    "policy259.json": "fbfb868ba35fa596061a362932f82de989f5bb799db2baa12fd7bddd78488054",
    "stock260.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
    "steps260.json": "4009b91411d7e9930148c868390ee8069721d3a66bf17b5facb294202e8b0450",
    "begin260.json": "50c6db231f2c289965a2fe20ddef574613a5d68e515b42ae06dba16e13aeac6f",
    "build260.json": "7cd4631b4a8c108113ca0d740429d941be89be85725b4792b3d94695ed269cb6",
    "entry260.z": "6478e408d063337ae54d21fae6b41beb065d8738a78118fc4123832ca4cf998c",
    "expected261.json": "caa5118a4dd9cbdcc2be3885078e39c7e7e97b3ccc1d893d303605a4825a41cf",
    "begin261.json": "5d21e6bd6531094505c88fe762c676b50b42c89d79871b165f9d3d8bace7f61e",
    "built261.json": "f99586ee2d0b8993553df8ad68025574ec339a28d1b3468046d70d7f7acf49a5",
    "spent261.json": "da4b2c8f7ab79ba54a3b3998984c333ad34d514f870f576fd508442ccc3eed82",
    "measured261.json": "748b238d32eb64428440d327b14857212cd9890a650944af7c30ead432cb5dd8",
    "resources262.json": "ee14aea3b1f6625c0a2f98a4259e4e660afa782fea1cd4bb029c840d14c8d817",
    "monitors262.json": "5b3c06390dfebfdecf8541e3b85b4c3ee3431bfb41f13c8c2c5b1e1739f4ad08",
    "faults262.json": "949d656552f9896fcc0d962f6f9afe8bd8e823b649923d461cee7f7ce22fdb2f",
    "attest262.json": "b9817f4874a64790f8b529f84f529beec3fa6e3050be203870dc8a79d3d992a4",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_image257_memory.py": "787310bad0a913cfd3e5c98ee16c7c394a7319f9247bf72509196e69251c9dd6",
    "lab/portable_gpu/dream_mma234.py": "77bcb28d99a575984513d2c64a442d98e7fe6ebb23cfebc026a9637f7df03a0e",
    "lab/portable_gpu/dream_expert110_cuda.py": "0e1aa86b830dd027035d5c49457430b2b53e9b0203fd22e46f9227983c6130f6",
    "lab/portable_gpu/profile_mmq.py": "f4dd2579f2ef0578dcc14548c49c020ae1ab25357f773f1c61a2dd03ab5fb6bf",
    "lab/portable_gpu/profile_live_routes.py": "bf6cc98c3bfef54d985e417d82bad238c577e3008e3bc57d11887e93cf104b40",
    "lab/portable_gpu/dream_tail259.py": "0f5081c86bc4212ba8b3d9b783d7705e76ff39d8a10078fa927251b8870e161b",
    "lab/portable_gpu/dream_tail260.py": "694298b198733a2c4f3ad28312acbabc5e0cba3b22ef370f3e78d956c088de30",
    "lab/portable_gpu/dream_tail261.py": "832afd9b131aea134a6431b030d8f82f23e342b8a137c7d3b339d4c3f9052cbe",
    "lab/portable_gpu/dream_tail262.py": "998324ba83999a37b4457ecb3059046ed97518f59e6e598061d380fa19f287a7",
    "lab/portable_gpu/dream_tail261_host.cpp": "6593b4c8ca115c7719ed40e6dc56096bec510c5e60fabedc6bdd149a06b5d9b0",
    "lab/portable_gpu/lease_exposure.py": "34210bfc990152f2cca601b3ec614bd5a93b13ad7ac93353a75ba0fa40f548f1",
    "tests/engine/test_dream_tail259.py": "9e2f6f0b0562423455e9eb07c2578d63ea0a534220ebbab1a3a6078c37e708d0",
    "tests/engine/test_lease_exposure.py": "3f118537e276417303450879ac6f6a7c0f912f7d837bc06b1461120612c31a41",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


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

    parent = parse("lesson257")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["attest256.json"]
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY),
        "changed predecessor",
    )
    report = audit.transcript(raw)
    faults = parse("faults262")
    need(
        report == parse("attest262")
        and len(faults) == 21
        and all(
            k in faults
            for k in (
                "damage_control",
                "damage_candidate",
                "partial_tail",
                "late_wait",
                "global_reduce",
                "extra_process",
                "missing_holdout",
                "real_execution",
                "faked_release",
            )
        ),
        "incomplete negative controls",
    )
    return parent, report, faults


def diagnose(reports):
    parent, report, faults = reports
    need(
        report["steps"] == 12
        and report["device_time_ns"] is None
        and report["cases"] == 813
        and report["resources"]["unchanged"] == 128
        and report["archive"]["mixed"]["empty_opportunity"] == 8,
        "unverified diagnostic scope",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["attest262.json"],
        "level": "static_offline_SM86_and_exact_host_addressing",
        "hypothesis": "share_expert_Q4_gate_and_up_for_adjacent_logical_fragments_to_reduce_repeated_X_work",
        "observation": "fewer_logical_X_loads_are_possible_but_registers_rise_and_some_panels_contain_no_pairs",
        "report": report,
        "refused": faults,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "predict_runtime_or_bandwidth_from_per_expert_logical_X_reuse",
        ],
        "unresolved": parent["unresolved"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "distinguish_savings_from_extra_handling_on_opportunity_and_no_opportunity_inputs_before_any_device_screen",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "tail262_memory",
        "tail259",
        "tail260",
        "tail261",
        "tail262",
        "support201",
        "packet214_worker",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "image257_lesson")
        proof = p.plan.record(db, "image257_evidence")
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
        for key in ("tail262_evidence", "tail262_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "tail262_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "tail262_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["attest262.json"] and encode(identity) == encode(INPUTS),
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
