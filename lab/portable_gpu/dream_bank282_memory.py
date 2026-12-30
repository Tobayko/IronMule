"""Record the falsified conversion hypothesis separately from observed device times."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bank281 as audit
from . import dream_bit272_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "c2147ec3ff2fdbe6ad4480eb27ad347fe90425cedfc053aa763765efc1017b24"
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
        "begin261.json",
        "attest262.json",
        "attest271.json",
    )
}
PINS = {
    "lesson272.json": "6920b9334354bc74e084490e9a3ec92fc7e876d580902a3bc70c65c4f099b5a5",
    "pre274.md": "13704fdee3df4ccfd2c1afda8a2986566e155160b1a7289cab4c092afcdc750e",
    "pre276.md": "504d912b37284223b6b90c3c5a08dd380f0ed2d163eae6f774c7f0c60c11ca38",
    "repair276.md": "d9ae397e6b7149dc28cf76e51bb4d5c6057347e1f25e01b6155f6de6d01e06e3",
    "pre277.md": "509e37aa62742117cdd8dfef27413b93b1359d35ed5ad377dbaf130c3cbeb412",
    "pre278.md": "a2c82522e7f94775abf8ee6fc9daac80450813a2ecbede53527c5c85deb8458c",
    "pre280.md": "2bd8e510230b50395eab9d8e00b3df3d63f87d44dcf2d7cc2575b80c6b834acd",
    "intervals273.json": "a122ab8dc95e93bb3bcade083e8a127e44e5c5ed6553e222e09aceaa828fb57e",
    "policy274.json": "e4004f0538ecbb4ea122b238b14ebbce28800ec0ecf682a3358d651429f3c62d",
    "frames276.json": "a6163f817057db782a6d9baf1a679f9084c73960d10b7e4eb129fc60209b6f25",
    "expected278.json": "0be7a31da587cee0802c01c41784cf27983e633d9c323ea3061070bc823ab0ad",
    "record276.txt": "892040dfdfe7dceda647b8af1a4e862ebaa0f1b620eed2c4983c4b9d8cc1ff8d",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "monitors281.json": "a243c3b8e20a75665dffb0896d67ae94ba71209d2dea8fe2dfbeaab9b0fec66e",
    "attest281.json": "1fb1baa3866e14a797a2574b4ded59f428200c45bbaf5983cdb84b78bfdd0e8e",
    "faults281.json": "9366da6539e7535d77cdea21c0f1da52e71e6993ce5d848be30e834f7fedfd0b",
    "sessions281.json": "a551c046871f9c1ce0604e4fe556d789d4db5390bf5b50d65320bb9a8d73b7ca",
    "entry-expanded.z": "4bb20de0edbd5d2a76713e9cac696642c1c4a4f6f6be3111d0ac292bbf35d790",
    "entry-packed.z": "572382272df23278b69203b6e94569c136be2dfe515692197338a7caacaec39b",
    "entry-permuted.z": "fd9ae85d375078be384d3edc21df552defa0aba0239b5886246869dd67e6783e",
    "entry-reuse.z": "9bceb9dfebd7c2a2e587f95c16525aa023fc5dc4f5b3f3fc7fd5b0d4f11df680",
    "entry-separate.z": "86755deb0a6a8ec839d684241aabbe82a551648df8790093fec5b43d6ca79d9c",
    "sass-expanded.z": "5e63aa47b5ddca29b7e3a5eecf2c5a262e1621cb07136634703e889bc0221e86",
    "sass-packed.z": "15d7a2b038e0af126f936a0b89e0c302afeeec1cb85ebb2f450e48def657873e",
    "sass-permuted.z": "733cb7c5eed8ad525e1a02ab47ae618f84bd500497338e2ddb2b762fc3174e0a",
    "sass-reuse.z": "60496573f4120c4f32f46c1d826a9075bfff3909053b76458d94c774893e1232",
    "sass-routed.z": "fca328a67c37f2d4a98b3d1157838e30971ad387f3f53d64c30e5af7bdcf1a15",
    "sass-separate.z": "95cbc0106295d610b296b8e8ba3e0403bcbb82ad9c608fd448de2a425e9fb094",
    "stock275.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_bit272_memory.py": "8e6b5e36b9443658aa9f28fd048597480bda467b7c047c785ab588055df1c35b",
    "lab/portable_gpu/dream_mma234.py": "77bcb28d99a575984513d2c64a442d98e7fe6ebb23cfebc026a9637f7df03a0e",
    "lab/portable_gpu/dream_tail262.py": "998324ba83999a37b4457ecb3059046ed97518f59e6e598061d380fa19f287a7",
    "lab/portable_gpu/dream_bank274.py": "439188098fd9ec7b152471b79a82436637d8dac7e54ce9229ebc3836c45d3e72",
    "lab/portable_gpu/dream_bank275.py": "52bdb2c2e949993e750946b3dc973c6dfe93650cb1c5595729a571a9ecdfc0f9",
    "lab/portable_gpu/dream_bank276_capture.py": "45ff69125f182ef5b8a26d0f72de2417785543831c1fe6576c595091542df5b3",
    "lab/portable_gpu/dream_bank276_verify.py": "2f3e7934299c730a6d48beadebb2c94d6577b87c45189dead6711efa6d769363",
    "lab/portable_gpu/dream_bank277.py": "b329be2895f5c3b82a9325f6e06b7deeffcef2530613400fa4b428f6daff8e48",
    "lab/portable_gpu/dream_bank278.py": "c2d8db3ac7027953638cd6372b6df327994e156f41b9cdcf83106503df565d9b",
    "lab/portable_gpu/dream_bank279.cpp": "181306c1d31fa4acb8b9679065b88f12174cb06e8184312297a2aecd7ea67c14",
    "lab/portable_gpu/dream_bank279.py": "077b4e58296725f17f2c516db45c3cda95af79cb90f01de2ed43c2c3df40dcec",
    "lab/portable_gpu/dream_bank280.py": "656daab09bf8dd4f4b39836efba3332c4305826c09b74965f34e3afb071e64b0",
    "lab/portable_gpu/dream_bank281.py": "91e1c0bdaf0dbc265f52ec72e7cc33bca56878fae6cf4f52d0273a38ad5ed004",
    "lab/portable_gpu/lease_intervals.py": "624fb8a82ddf535b34be93a8669a1ccb178f9a61d0bbe7af5197f44644cf4689",
    "tests/engine/test_dream_bank274.py": "85c9f6c9d47b9906d70b02bc7ee93265a1d3ae46d71398b800af579f97414d70",
    "tests/engine/test_lease_intervals.py": "9617169cc10ed12de01365907aa9e272ad65c7b8c0c5554c39967fba432843db",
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

    parent = parse("lesson272")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["attest271.json"]
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY),
        "changed predecessor",
    )
    bundle = parse("sessions281")
    need(len(bundle) == 22 and not set(bundle) & set(raw), "unexpected session binding")
    data = {**raw, **{name: encode(v) + b"\n" for name, v in bundle.items()}}
    report = audit.transcript(data)
    faults = parse("faults281")
    need(
        report == parse("attest281")
        and len(faults) == 62
        and all(
            k in faults
            for k in (
                "live_child",
                "silent_compile_error",
                "wrong_parent",
                "device_claim",
                "tail_loss",
                "wrong_answer",
                "adopt",
                "capture_reuse",
                "readout_switch",
                "reuse_shift",
                "permuted_operand",
                "alter_frame_rehash",
                "device_switch",
                "charge_override",
                "drop_sanitizer",
            )
        ),
        "unverified controls",
    )
    return parent, report, faults


def diagnose(reports):
    parent, report, faults = reports
    need(
        report["workers"] == 51
        and report["gpu_ns"] is None
        and not report["gpu_executed"]
        and not report["activation"]
        and not report["approved"]
        and not report["g2"]
        and report["predicted_conversion_delta"] == report["actual_ptx_delta"] == -64
        and report["actual_physical_delta"] == 0
        and sum(v["both_paths"] for v in report["panels"].values()) == 663552,
        "unverified device intervention",
    )
    episodes = [
        {
            "design": PINS["policy274.json"],
            "controls": PINS["pre274.md"],
            "observations": PINS["sessions281.json"],
            "contrasts": PINS["attest281.json"],
            "hypothesis": "retain_nibbles_to_reduce_shared_storage_and_physical_matrix_load_sites",
            "outcome": "observed_all_packed_layouts_offline_only",
            "next_test": PINS["pre277.md"],
        },
        {
            "design": PINS["entry-reuse.z"],
            "controls": PINS["entry-permuted.z"],
            "observations": PINS["sass-reuse.z"],
            "contrasts": PINS["sass-permuted.z"],
            "hypothesis": "explicit_same_lane_reuse_removes_64_scalar_conversions",
            "outcome": "confirmed_in_PTX_rejected_in_SM86_machine_code",
            "counterevidence": "both_machine_loops_already_have_64_conversions",
            "next_test": None,
        },
        {
            "design": PINS["pre278.md"],
            "controls": PINS["frames276.json"],
            "observations": PINS["expected278.json"],
            "contrasts": PINS["attest281.json"],
            "hypothesis": "shared_layout_and_reduction_match_coordinate_oracle",
            "outcome": "exact_CXX20_projection_CPU_hidden_states_model_weights_and_artificial_cases",
            "counterevidence": "no_device_execution_or_full_output_comparison",
            "next_test": None,
        },
    ]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["attest281.json"],
        "level": "offline_machine_structure_and_host_model_only",
        "episodes": episodes,
        "report": report,
        "refused": faults,
        "forecast_rejected": [
            *parent["forecast_rejected"],
            "physical_half_conversion_savings_277",
        ],
        "skip": [
            *parent["skip"],
            "infer_machine_savings_from_PTX_or_device_speed_from_static_counts",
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
        "required": "establish_actual_occupancy_traffic_and_equivalence_on_a_funded_isolated_device_first",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "bank282_memory",
        "bank281",
        "bank280",
        "bank279",
        "bank278",
        "bank277",
        "bank276_capture",
        "bank276_verify",
        "bank275",
        "bank274",
        "packet214_worker",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "bit272_lesson")
        proof = p.plan.record(db, "bit272_evidence")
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
        for key in ("bank282_evidence", "bank282_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "bank282_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "bank282_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["attest281.json"] and encode(identity) == encode(INPUTS),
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
