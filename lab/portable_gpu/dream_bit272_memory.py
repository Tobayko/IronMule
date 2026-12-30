"""Remember a CPU-only intervention, its failed alternatives and the hardware boundary."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bit271 as audit
from . import dream_tail262_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "050e9f965bfcf4e07332b7b0c8644c20a7b4a46911dcdb4ff33b4ea9030435c6"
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
    )
}
PINS = {
    "lesson262.json": "9ad15b6e4d69bebb995a3ade5c97b72dc7b02c0f8eca85ef9f6ee12ec78ff6d4",
    "pre263.md": "0233525b90468ae69c94c92c392c32ef190b8203e6153d08a48852d73da9bb7d",
    "pre267.md": "12217cdb754fe62647a145f365063ffcae3da26e1c87a95261f4c42cbb68cc38",
    "run265.txt": "cdf1dbbd163c5ec7fc64969e74c170c993d38076f5ee29558a2d7de10a853316",
    "run269.txt": "68654fe5b1b2db030df6b443dcf94784a3ada8bdc7208c5ad5d7643dde495346",
    "plan264.json": "4c41ce63aed68c9d743feb371f8f96522b73b43371225384d1084db6941ad2aa",
    "plan268.json": "f147f6f33affc99f43d2e42a1a775ee0b9d720bd5ec852ced697e20c3e6614b0",
    "monitors271.json": "2fb97d9c641add7b877565f814d4052ebea041c88cb0b9dc2c8856ad5b84547a",
    "panels263.json": "442de34f462606c7dd25dcfbed4c3b1439080434d9af22f1ee3a93392a4f3f5c",
    "panels267.json": "6508f85012aaddd92e492e62ac635378503d70f320ca67bc8504ffc374d41124",
    "discovery267.json": "0200cb566be6cd2e7d0e2feedd14e16e87bbf79f28030c01190abcf354e54967",
    "decision266.json": "e741020f9090cbff77eef3daa680e952930c330de9480a3dd17238267049df60",
    "decision270.json": "4d8b6a8c6947b78b4d18f4f335cd53ea15ae82b6a47526d6d836c3dc394c75ce",
    "attest271.json": "903cc12e46416bdb37a657b7f877aaf4a3afdd335c648e8077a98e10b5823405",
    "faults271.json": "50e52e939f10d1484108f9b43477861ed7d90e36e58b7fe06bd9ddbd31f0348b",
    "sessions271.json": "003dbf8a46f04551723138587aa44618400bcc7c0002a6eb2553fbb7d2d3adf9",
    "cpu2650.z": "83d3191020f18baea1f3a32841e855408ea05030fb51edbc2e803b24ed1f72ee",
    "cpu2651.z": "f0cbceb8d739d5fd06e206df19c26abca868ea918646d7c806f14e0dd3b444aa",
    "cpu2652.z": "cbe056afaec67fabd05e8c2b5676d19d3c14004fa09afd9a4e56359626584e4d",
    "cpu2653.z": "87da178a511bf9be3b5da51d7039ecb36c063d3e262cacc155bf4df29ed5ded8",
    "cpu2690.z": "16947ce89593cbd28f21d04131c1f42f0bb1ac4bd910640d9c835de05fb45bf1",
    "cpu2691.z": "6f84c32d43b83735f80397e86563ea7194ea807d46ac79aa00276e83c9d48f54",
    "cpu2692.z": "f536ce65d4bb0bf8637808b3a890d5acc592f8599b851d45efb5161475d77f9a",
    "cpu2693.z": "fd227da564b54c94f02d23054ce8a76213acecc7fde0b44185dca3321de5393d",
    "cpu2694.z": "3ab42f04c52e6b6d23fd8c0388f7cd79204e6ab9dc821e650a3b99fc701380ad",
    "cpu2695.z": "ac258aee4b105c71a4d6bba4f6c622e23136e5f9186bbb359d07140d71d390d1",
    "native264.s.z": "f4c28e8adee903543ffc10c7e5348a964886365a625eb207c592cd9ce3138d79",
    "native268.s.z": "1c5078cdd03e0c426ca2016b7e6c48f135aaf1bc577cf6e6b2ec64f5791fc22e",
    "panels266.z": "90a9ccf0b5203628c6b5d2a85b582993f0f87e3017d87cff2f6e26c286562670",
    "panels270.z": "e96a01dc3445b40f8cfe65f7cbfc864c117ba4417a94475c40b1c5aa7bd2f515",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_tail262_memory.py": "86978a0f48a6077b7af46c4ecd11b0f8c33ae9e80aede7782cc7c59d71397d9a",
    "lab/portable_gpu/dream_chain246.py": "a3e22d747d2a76612888d95d344a8df549a09fa9cbc5013127887ec2bce2eb4f",
    "lab/portable_gpu/dream_chain248.py": "ff51bd0a769a7b013f7c24b3e982f9cd1783088deedd9e38c76dc064ff411fc0",
    "lab/portable_gpu/dream_ds232.py": "4198701aa49e352bcf9c9fac42be35bbf60869b951fbbfe02044f3629d252dbd",
    "lab/portable_gpu/dream_quant227.py": "d5c68f69f50c44e4e8bcb677284a1baa3e9226bb0503c61ad2b78bc534e23d99",
    "lab/portable_gpu/dream_route_data.py": "277e94f07b6cd79cb61bec20b0451b18dcfb4c9c1a3a920913752a1c900ed54d",
    "lab/portable_gpu/dream_route_host.py": "ba6a9944cf9d6f0cfc49d624b5c61ceb9f2fedf78833e6f67b39a19d3d818032",
    "lab/portable_gpu/dream_support201.py": "e200722e64369714866b9f4f74d4862ccda66465f499717852175115ebff987f",
    "lab/portable_gpu/dream_tiles263.py": "fca50843924d15ea4afb9e441a15aa021e2baeb397522111133e3e0afa892703",
    "lab/portable_gpu/dream_tiles264.py": "754e40eb904c1eacd78b74d7441675e861bf6374dc7d0b09121e232e6d9a28a3",
    "lab/portable_gpu/dream_tiles265.py": "92df53963d45cdaadab6c89a364b9e7d9e7b19c8f6237db896390f148feea945",
    "lab/portable_gpu/dream_tiles266.py": "7ed1e93cddb16b61a11cd8e7a6ae92beb4f86f229228937651eaf75a48f4b2b6",
    "lab/portable_gpu/dream_tiles264.cpp": "77b7614422ab3220464657d0fae7a2a816db75e134f87f57edc6d405d03f3f9f",
    "lab/portable_gpu/dream_bit267.py": "4ff1b7e559c6852b7286b4cfe73dfbb6b59691d837e6071507c69fcdc133053d",
    "lab/portable_gpu/dream_bit268.py": "f55d2baf7dc0b69f552114d40b36625cbc5851a29fe2e0482a0f0e77ab488154",
    "lab/portable_gpu/dream_bit270.py": "442cfb9cee8da43a70122361b32b3f884708cd0b65c855fa7f4df0ac386b38a3",
    "lab/portable_gpu/dream_bit271.py": "a81c885efb14d1fda1496bc8730f0d5c2d6cf1ed29ce574aad01abc51ff60a60",
    "tests/engine/test_dream_tiles263.py": "d4fdd3437a066c3a009b50c950a2267cbe9e19df3df60fb72eb79f91ca09fa8a",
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

    parent = parse("lesson262")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["attest262.json"]
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY),
        "changed predecessor",
    )
    bundle = parse("sessions271")
    need(len(bundle) == 26 and not set(bundle) & set(raw), "unexpected session binding")
    data = {
        **raw,
        **{name: encode(v) + b"\n" for name, v in bundle.items()},
        **{f"run{tag}.py": raw[f"run{tag}.txt"] for tag in (265, 269)},
    }
    report = audit.transcript(data)
    faults = parse("faults271")
    need(
        report == parse("attest271")
        and len(faults) == 46
        and all(
            k in faults
            for k in (
                "other_cpu_265",
                "other_cpu_269",
                "wrong_panel_269",
                "last_output_265",
                "control_substitution_269",
                "unbound_identity",
                "device_switch",
                "remove_round",
                "changed_argument",
                "live_child",
                "forged_discovery",
                "approved",
            )
        ),
        "incomplete negative controls",
    )
    return parent, report, faults


def diagnose(reports):
    parent, report, faults = reports
    need(
        report["processes"] == 22
        and report["gpu_ns"] is None
        and report["model_answers"] is None
        and [s["measured"] for s in report["trials"]] == [3240, 10800]
        and report["forecast"]["mixed_none"]["median_positive"]
        and report["forecast"]["blind_none"]["median_positive"]
        and report["followup"]["PM_vs_M"]["any_loss"]
        > report["followup"]["PM_vs_M"]["strict"],
        "unverified CPU intervention",
    )
    episodes = [
        {
            "design": PINS["plan264.json"],
            "controls": PINS["panels263.json"],
            "observations": PINS["decision266.json"],
            "contrasts": PINS["panels266.z"],
            "hypothesis": "share_expert_weights_and_reduce_eight_integer_groups_together",
            "outcome": "heterogeneous_results_and_losses_for_low_fanout",
            "next_test": PINS["discovery267.json"],
        },
        {
            "design": PINS["plan268.json"],
            "controls": PINS["panels267.json"],
            "observations": PINS["decision270.json"],
            "contrasts": PINS["panels270.z"],
            "hypothesis": "replace_scalar_metadata_unpack_and_round_even_when_no_pair_exists",
            "outcome": "supported_for_local_strip_medians_with_and_without_pairs",
            "counterevidence": "pairing_after_the_change_is_not_a_stable_additional_gain",
            "next_test": None,
        },
    ]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["attest271.json"],
        "level": "direct_controlled_local_CPU_intervention_on_Q4_K_DS4_strips_only",
        "episodes": episodes,
        "report": report,
        "refused": faults,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_Q8_K_or_A6000_speed_or_full_model_accuracy_from_DS4_CPU_strips",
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
        "required": "use_target_specific_layout_and_controlled_observation_before_transferring_the_mechanism",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "bit272_memory",
        "bit271",
        "bit270",
        "bit268",
        "bit267",
        "tiles263",
        "tiles264",
        "tiles265",
        "tiles266",
        "tail259",
        "tail260",
        "packet214_worker",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "tail262_lesson")
        proof = p.plan.record(db, "tail262_evidence")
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
        for key in ("bit272_evidence", "bit272_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "bit272_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "bit272_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["attest271.json"] and encode(identity) == encode(INPUTS),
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
