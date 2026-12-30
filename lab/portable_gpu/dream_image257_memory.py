"""One privately linked image, a stub-only loader and no performance labels."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_witness253_memory as prior
from . import dream_witness_attest as audit
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "75003c38feacca43c9876502a438e33e0c936408135ac804b090984887caaa6c"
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
        "cuda250.json",
        "commands250.json",
        "direct251.py",
        "measured251.json",
    )
}
PINS = {
    "inventory.json": "aed49ffe44b52e4445c21cfe4476bf8f7093d3a32ba7d57e9dc6bb96ac82dca3",
    "steps125.json": "a129131e4d0a9fe945b3e6d680662cf8af499c7df7a4c205d2fb9f243c62cd81",
    "compile129.py": "dd5532cb155fd8d6eb68e06b6a0bb677c053d25dba5009c7d95f01f373475e08",
    "staged.json": "8943e906b0413c84f3f09776e9a56b6be291eaf6c61228f424d3920308fd5c32",
    "routing.json": "2cdd14c910a27a84d4aebe65d077cb4ff3e2cc4397c9fe93a7802e775c70fa15",
    "link129.json": "12f76687c0d74ab5f28444f1abcd30121da3a7d92b80b9e0ba8b46426ead2f9d",
    "pack129.json": "7240ab648036aaa14728178caafa847106f78b39769b4d6469a39e53527b1a76",
    "lesson253.json": "f00f7d818a626c2778d9e4785f5a65599cfc5cf0a7d2a8d3ddcfc0da6122c4b2",
    "pre254.md": "2e2fd1817065c08e99c1a58df5be5f034d2569c647393beb9f013a092d61135a",
    "begin254.json": "3b46f34b9a4a0bf361d60ff70cd6c6828053c2b36ee58783619b87b1934c18eb",
    "build254.json": "ea33ce863a01f39835f72615e0462cf9970896ce7f8e85243742070052b97d78",
    "beforelink.json": "70d22c0a80de7a4852609adb3be2b07579293022d6107406edc1951863f99080",
    "afterlink.json": "c01cdff0a3cd8787dbb8f21b2343e5c885d0176f2200c758d14b5e20c96d7814",
    "nm.json": "ec0d66f37e647baf4e2d5a829cc18dd0db0ea2ed085c93bd8d37f6357923ba42",
    "nm.z": "dc786c7ea6c6740ebb6e11ffc9b10ab6c04634695acfa205f754f57a506faed6",
    "program.json": "b5b26b01ec40aaf23ce730bc326ead314d366d517b15b3e7625857dd04e3080b",
    "program.z": "8429d60cb59935722d33f7b4d3e22ee4a31022022e8b89cd6d1b6c005514312a",
    "dynamic.json": "8965ed7559b1b5f0425577fd61494d6f6b443257377f26c3f234a974671c3d63",
    "dynamic.z": "50f5c699ce6d5a2145f7fd827d3b62fca7a2212918a0550503798f856e02481d",
    "beforeloader.json": "37d0b4d84f3b2a6dae8c15677322fbdacb518bc59d1af16b7683505b875f4d4e",
    "loaded.json": "249d0b8376e1cbff2ea3c2df11d4d796b8e3437be6c0afbf5599d3240a004d08",
    "raw255.txt": "648d25f646f7062a27e7e0aa186a1cdaea565b8a809b9c410d168a9d462b1a30",
    "abi255.json": "50643762b6d32f693095afa6969faf68c1d791260bb2435f51e2d555b106e990",
    "image255.json": "7c61811d6286af76e58073e4c5b19ec933f8dee9383ee9df4274ecce6034c79b",
    "payload254.json": "2f27b3f684bbe28789135aafb9aad43cda1729497f6fe37cc11eabebcb5bbe60",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "direct254.py": "f79baf6d0deb5e08727c7f0a728ab5127adbea80af8516d9ad350e97de621c77",
    "monitors256.json": "464fcc19c5c665ce1f622126e58312f0f817124798f6233d168df60cc57857c6",
    "faults256.json": "dd5775b447057f1188c4142b26512e76b60f95fc90e4551cae09dd39a2a6fc8c",
    "attest256.json": "5e3c558a091ca1f26909a8a8437c94e2edcfdc4e96e6d297041cc50c6e5858a6",
}
OTHER = prior.OTHER | {
    "ironmule/ggml_binary.py": "18283ad7a19e585b23c6a8c915a930904f1610b74bb5372f94804975c0d5b924",
    "lab/portable_gpu/cuda_check.py": "351e16878e3be25218a93af9a731cad68556376784304d04fd1405203ea46f3f",
    "lab/portable_gpu/cuda_dream.py": "bafb069520911fe6c3a39b3dfb853f95270a00cce51e268ab9556c5f7df22076",
    "lab/portable_gpu/dream_backend129.py": "e83af656f17172e6b2c916bf032b41aeeb639bdb898c468b4b782297482c9a70",
    "lab/portable_gpu/dream_image129.py": "82572dba88ab2e0e29aadfdf9504983465a0cd29f0db08767ba311809c3ae5b9",
    "lab/portable_gpu/dream_backend132_memory.py": "65bc358f12c45a7ccf5641e9cb9cc36e85eab659064ecd30f6b4998b3afdc7b2",
    "lab/portable_gpu/dream_route130.py": "4313093ec6ff47fc3928e290111c9d6991e508303c388925d62f9859e085cd8d",
    "lab/portable_gpu/dream_witness253_memory.py": "cdf126397b84e8520989a577140662211e383d08f06d4b2b3e3c69c9605195ab",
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

    parent = parse("lesson253")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["measured251.json"]
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY),
        "changed predecessor",
    )
    report = audit.transcript(raw)
    faults = parse("faults256")
    need(
        report == parse("attest256")
        and len(faults) == 29
        and all(
            k in faults
            for k in (
                "damaged_host",
                "old_dso",
                "damaged_device_0",
                "damaged_device_144",
                "live_stub",
                "worker_survives",
                "missing_down",
                "hidden_overlap",
                "extra_write",
                "server_approved",
            )
        ),
        "incomplete negative controls",
    )
    return parent, report, faults


def diagnose(reports):
    parent, report, faults = reports
    need(
        report["isolated_steps"] == 21
        and report["offline_only"]
        and report["foreign"] == 7
        and report["invalid_calls"] == 14
        and report["slots"] == 78
        and report["objects"] == 150,
        "unverified diagnostic scope",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["attest256.json"],
        "level": "offline_graph_free_image_with_stub_and_read_only_process_checks",
        "hypothesis": "the_two_instrumented_objects_can_replace_the_legacy_observer_without_changing_their_device_programs",
        "observation": "both_device_programs_match_in_the_full_backend_and_all_symbols_resolve_in_one_mapping",
        "report": report,
        "refused": faults,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_registered_execution_or_improved_latency_from_eager_stub_loading",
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
        "required": "verify_real_device_routing_and_independent_trace_provenance_after_conclusive_cost_and_workload_coverage",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "image257_memory",
        "witness_backend",
        "witness_attest",
        "witness_runtime",
        "witness250",
        "packet214_worker",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "witness253_lesson")
        proof = p.plan.record(db, "witness253_evidence")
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
        for key in ("image257_evidence", "image257_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "image257_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "image257_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["attest256.json"] and encode(identity) == encode(INPUTS),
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
