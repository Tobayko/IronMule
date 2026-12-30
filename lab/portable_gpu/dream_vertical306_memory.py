"""Retain both correct predictions and numerical decision losses without a permit."""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_header297_memory as prior
from . import dream_offline_record as journal
from . import dream_vertical305 as replay
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "be92bdafcc3c16ed77f1253b4c60ece227d257832c77a86a23949a6225d20573"
NAME = "vertical306"
FROM = "header297"
PREDECESSOR = "lesson297.json"
PRIOR_TRIAL = "attest296.json"
TRIAL = "attest305.json"
MODULES = (
    "vertical306_memory",
    "offline_record",
    "vertical298",
    "vertical299",
    "vertical300",
    "vertical301",
    "vertical302",
    "vertical303",
    "vertical304",
    "vertical305",
)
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
        "attest281.json",
        "frames276.json",
        "attest290.json",
        "attest296.json",
    )
}
PINS = {
    "lesson297.json": "aadd1a51a234775c41dbd12caa5743e300e87151703db588516c667933f2ffb8",
    "pre298.md": "e856655f82bc510478b4ccff9bca8531c4f7c9444b1dddb97d8244648a619b4f",
    "prelearn.md": "3241cf59a349b71f316b3cd4815ee60b243739c7950f38afd9b26d05097e8ea1",
    "panels298.json": "1142607ee8d11e1270e2674467dd1da57a28f8d496b9392530f4065a7d7ab6fa",
    "decision270.json": "4d8b6a8c6947b78b4d18f4f335cd53ea15ae82b6a47526d6d836c3dc394c75ce",
    "plan299.json": "ced9581d092b2dc41b3da5e0c923eb06f1cf627b9891ff5478c6a3cd6753b37d",
    "seal302.json": "de4f29cbc341fc99ac52cb6a070001bc5f1bee85e432cf6ec9ba6c91de09926e",
    "forecasts302.json": "3815a4f327d3604fbe7f95e4f9edef806063d1d100c8d143f49114cc3227f1c0",
    "decision301.json": "283cd8f186974d0d510fb5685db970f17335433c8b91e44261ec3da92d6b5e55",
    "decision303.json": "f160c083807205897af2158bf58dc20b667c59bc8a32e309c91423cc6cd78569",
    "scoring303.json": "162ca7f617e58c22ad18b5350b9327b1c79269eca11ddbd35a5ecb6d39638c0b",
    "audit304.json": "3fed12c9d7ffe46ba8bf6048e99d24918b070be5dd65e30e2ce6fe504112713a",
    "graph304.z": "6de1c8480079ca653d7d7316d366b8cf1bab3af6875b5fd80386fc1aa2567eb3",
    "assembly299native.z": "ce36cb2437e9a3a48ae87078820a1ed9a20fd4946ecff14e936a1819c5263d83",
    "assembly299check.z": "8e0ac7c6396c0d6f7b4be73b3f16fdbbbe17ce040a6d2cd8301831ea632abe51",
    "sessions305.json": "a9d3e1f21e48e8c7074c6fae3df3b091e5a69b84138b0f852fe39c6fd8927b2b",
    "monitors305.json": "0fb9757b7080d5b629d099148c1a721553769f68e2e97083f1d21bbfb75239ea",
    "run300r0.z": "e6437bccd2fb3c23cafaf54b2d4b4cf7b1153e1418f40c85da48ea8f2f918d4d",
    "run300r1.z": "cee71d140e703cd22e50d8c3b9b372ff6ce5fda6eb680292ba77f204b2bd97c5",
    "run300r2.z": "ade4a50310f9710ea017e337d75fbed8ddb33b9d7ed069b55eed7f5481927ed9",
    "run300r3.z": "65dd2bd7d8e94ddeaae57704840fc4da49d5a29ef7a87c75c8506cb16e29be5f",
    "run300r4.z": "f1ef8fc567c6332683330036cedafb064e1e8e0015125c0bd81480210d95b818",
    "run300r5.z": "2379a95ed870b6c287a66b70a0a3ae77628f83ce47a8bde7d99a4b65f2cb42d2",
    "run300r6.z": "a6ad2d690d6bab726995fe39c597e6d54d4cafc7f73980104c78e83d881eb47a",
    "run300r7.z": "15306952bcd1cc46bfdb56ff404d9dd62ae8ca43ef05441657380186ddddb8b6",
    "run300r8.z": "99c6a0149b66a706331d7b5010835d9255fad103d6f91c564c6187263108a2c2",
    "run300r9.z": "03581c4b9c20dec7b7251d42b93c281118c93941e35054f1a8489c3a3a7610ac",
    "attest305.json": "fcfb7c7feaeaa32aaec83dd93e4119ade925e0b51bffba9493cd6badd6c1860d",
    "mutations305.json": "0fa45da55d220a2cd083f6054540f55921b423b86d3bc541c7c0340c67c4347f",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_header297_memory.py": "4956176217ad6f202150f0c6ff3bedfc65eb2ca82be8c864cd8540f6b699821d",
    "lab/portable_gpu/dream_vertical298.py": "22f6fa07ad1a9cb38d6952d98df4c22bd905d1ce9d320636c88fbc94188eac42",
    "lab/portable_gpu/dream_vertical299.cpp": "5fe8c77b7634d77224daf1dae9822772de669df367b61ff1c1d18a4dac4effe9",
    "lab/portable_gpu/dream_vertical299.py": "cfd5300ed492872ca6a08f61317b3104e826309f32179431e1b65cefe396fee9",
    "lab/portable_gpu/dream_vertical300.py": "c6c7733400942bdaf0759fa7b5aa51b97a898f6792cf078da47fd2d6283f7538",
    "lab/portable_gpu/dream_vertical301.py": "3bde99b1698f5961f7585b0ff82237ebbd9e89314a0d081f8536d942d05867cf",
    "lab/portable_gpu/dream_vertical302.py": "7d4a0511f2c35a327ff410f9cb5a7d6bced6aac4f2b2e8ac122368bf7c1570e6",
    "lab/portable_gpu/dream_vertical303.py": "bb84fc41e8cb49ef078b47c6d493b3bcc158e76ef1d2898f5d87fe0c9104329c",
    "lab/portable_gpu/dream_vertical304.py": "f760a583082edb93bd7cd7938b4a9b76fae47a6bdb3b50ef1a6d11c36c20b8e0",
    "lab/portable_gpu/dream_vertical305.py": "f8b72dced0293287c4f315e9be542d724625daf14930115c4a15f5e570c4888f",
    "tests/engine/test_dream_vertical.py": "a7e53b6a6f8bdc3f7574280c346c76134fcfd720c457be23e163f02a371ea120",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = replay.audit(raw)
    refused = json.loads(raw["mutations305.json"])
    need(
        encode(report) + b"\n" == raw[TRIAL]
        and len(set(refused)) == len(refused) == 81
        and {"wrong_chip", "changed_forecast3", "fused_float", "thread9", "kernel12"}
        <= set(refused),
        "unverified proof",
    )
    return parent, report


def diagnose(results):
    parent, report = results
    equal = report["observations"]["equal"]
    main = report["observations"]["all"]
    need(
        report["timed"] == 41472
        and report["values"] == 2333184
        and main["strict"] == 85
        and equal["median_win"] == 24
        and equal["strict"] == 23
        and not report["contextual_advantage"]
        and not report["learning_curve_better"]
        and not any(report[k] for k in ("service", "gpu", "g2", "cost_usd")),
        "foreign or overstated result",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "isolated_cpu_paired_factorial_and_held_prediction",
        "episodes": [
            {
                "design": PINS["plan299.json"],
                "intervention": PINS["sessions305.json"],
                "evidence": PINS["decision301.json"],
                "hypothesis": "independent_row_lanes_remove_horizontal_dot_reductions",
                "outcome": "median_supported_with_single_round_vetoes",
                "ablation": "row_width_integer_reduction_column_reuse_full_cube",
                "unresolved": "compiler_cache_interference_and_end_to_end_value",
            },
            {
                "design": PINS["prelearn.md"],
                "intervention": PINS["forecasts302.json"],
                "evidence": PINS["decision303.json"],
                "hypothesis": "more_grouped_data_improves_selection",
                "outcome": "rejected_on_novel_tasks_keep_simple_baselines",
                "ablation": "thirty_vs_sixty_cases_and_each_training_group_removed",
                "unresolved": "transfer_to_other_hardware_and_original_Q8_K",
            },
        ],
        "graph": PINS["graph304.z"],
        "audit": PINS["audit304.json"],
        "report": report,
        "forecast_rejected": [*parent["forecast_rejected"], "strict_score_ridge_302"],
        "skip": [*parent["skip"], "retrain_or_rank_on_vertical300_held_results"],
        "unresolved": parent["unresolved"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": PINS["decision301.json"],
        "training_labels": 480,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "new_task_with_disjoint_labels_and_true_Q8_K_arithmetic_before_any_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    return journal.remember(sys.modules[__name__], store, folder)


def next_probe(store, folder, identity, digest):
    return journal.next_probe(sys.modules[__name__], store, folder, identity, digest)
