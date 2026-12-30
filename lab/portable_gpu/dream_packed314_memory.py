"""Native Q8_K measurements and held learning losses remain separate from any permit."""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_offline_record as journal
from . import dream_packed313 as replay
from . import dream_vertical306_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "5217926b0808a64b92ec64043e1607cd3fca42a5b55fba1e1c6f4e49a9ce048e"
NAME = "packed314"
FROM = "vertical306"
PREDECESSOR = "lesson306.json"
PRIOR_TRIAL = "attest305.json"
TRIAL = "attest313.json"
MODULES = (
    "packed314_memory",
    "offline_record",
    "packed307",
    "packed308",
    "packed309",
    "packed310",
    "packed311",
    "packed312",
    "packed313",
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
        "attest305.json",
        "panels298.json",
    )
}
PINS = {
    "pre307.md": "8a671c0cb7221e91364f88e877e989ffa5d7e0c321cf5b98faa372710cba615f",
    "prelearn310.md": "27f502114016f2c56ca29213e99f738ceec58e6b898078218e8d90234842036a",
    "panels307.json": "008cbafb5ee2951d04658dfb765dddafc8a3eece15afe0dd374a576ce1fd1e81",
    "assessment.json": "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
    "packet.json": "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92",
    "comparison111.json": "861ff070ecbae404b58cee6e2c5f80163a3de6fa6d01d7e17ccb01aaecde0b28",
    "comparison112.json": "8ef26f7671b70a690b0086be1e3b0f4fff740bb5024a62fdd7fc0e66f5f5800c",
    "plan308.json": "558e62a0b7e243b76ab426eef9e3b21aaf151f6a7b88c36456bec41f7fb8a96d",
    "seal311.json": "1fb4acd9f79340439f266f72e2a7a19a808faf9bda015a5ceded13464ab9fe11",
    "forecasts311.json": "0115f21925f17710bc9fe9d464454d3803cd3298541a150e40fe1ee0059a715b",
    "decision310.json": "6f3d02484f1ecceb39bd1832f280f3a70346a17201b3aff2843eb99a14a26d3b",
    "decision312.json": "51621a2ac8105380115f51c2e6e474df81ccd1346e692561ea03f462bc94ef2a",
    "overhead312.json": "9fe12b78de4b87881085388d2158cc4a4d1a2aef78b0e80d049e2f888ea976a6",
    "assembly308native.z": "905047887c5ed7fee363a9c20a92e5b3bdc9c47e1042be4c125c9f414896bc3d",
    "assembly308check.z": "dd5e65db9ef240ed48d43ce3f7dfaac3c347345875f68f6866b14fd5b183af82",
    "sessions313.json": "e44df6fe220dba5b8d2d80cc312ab4ece54e521d9b3a506b0f3d17847bb24467",
    "monitors313.json": "433924f2d5ae5857972991d13eb2a6e6229e1b7bce94c22296958547a67266e9",
    "reference309.json": "271bfb95ea802922ad67cd1cf8a9a90e3653db08b4960f8d32a96619b9939596",
    "lesson306.json": "6d4f46926bf20d2d76156edf37b77b925ce16dcb9780e316cd18c482882a8c13",
    "q309r0s0.z": "f387b126543ce321ef3088911b176de925c099839fec7d6a87ef6d84adab9672",
    "q309r0s1.z": "fa8d4e508a814556df6548c1aeae011cbbb07cdacfe3a8b617cbb21842490792",
    "q309r0s2.z": "82d158923da9c73824279dded9102d4566b8d8cd9144efe1cc1dc8279814f956",
    "q309r0s3.z": "e64bdf5d9329284d15ad4de6bc97584e234a97327b73851ed5b74bb260b002cb",
    "q309r1s0.z": "f3c838acf7fc6ed06ac6d4d1ecc5de02cdeb10d1e61e4c0488b41bb8d61b0376",
    "q309r1s1.z": "5fd1ebe59f45ef07723cf565a1b8b5bb035288fc3c3afe6593c23d5cb83b17fa",
    "q309r1s2.z": "78e585960264477f434981073913a87180a356b2e74b3a76c2fc802cca4cc1e2",
    "q309r1s3.z": "d9a8fdb2794f5b3a80fc5b789fe70fa2ea601804af1ded27b2248b6f1ed7e1fa",
    "q309r2s0.z": "4a66f9a8e33aa0bc11f176722dee3e42aa1727f69863e52fa527e982b08dd6af",
    "q309r2s1.z": "d9ebf4a8c96803e8f290288a2adceceaad723fa31c38f3611f5d2b6a8467931f",
    "q309r2s2.z": "7ade594770b063c2551862f9802bf670e67d75633b061d575874ca9db44c3ebd",
    "q309r2s3.z": "cc83590ff9e6ba066ee63dac029683c44177da84c933354a8bdec2ae25959afd",
    "q309r3s0.z": "78707126a2bb0837efaa904e981bddad107707ea0bce785a8b10e17e0cc3b0de",
    "q309r3s1.z": "f5e9de92bbfa1cc3a06be50ddaad18fb26ff2e04fbb4711c7370f5cbbb92e013",
    "q309r3s2.z": "c9f05e5aa6a2a5f6626c8f747d0499a3ab5a62b8c410d3bed0a3b25a5401e017",
    "q309r3s3.z": "60a6db40f249ef786b8b62d5f5f6e261ca3855f1cc156f86f4a2903524c9e7ed",
    "q309r4s0.z": "84bdc7c946162297dc3c3278173617647ce37d8c3c28fd74591bf453b1233d79",
    "q309r4s1.z": "f4552308fb6ac8d4981e1c61fe7d674d7d5a2f4e99166f5f493379c71f0334f6",
    "q309r4s2.z": "30058c3af6faf0f6b762cc3a14604b723a8a7ded027afdd94ae380ae322977a9",
    "q309r4s3.z": "8543295b370f94e62b6dcd70a6669a0ccd9df781102c7ce163e1cd69f13f774a",
    "q309r5s0.z": "8ab40786f5d6e44f2a927d818825539636d38b51987d7a80ec96016716a87a24",
    "q309r5s1.z": "98e9821508865dd3fe7d11229f5a8947f5be2cca292d3736dd53f9e69d5b4436",
    "q309r5s2.z": "f530607f9532d0f8ded5795ba492970c181573e8c168532ad6ff84d765cb837a",
    "q309r5s3.z": "1595901678696ecc6dbdd056115a96cfb0c0122ecb84a6fca12a6f44ba9cd931",
    "q309r6s0.z": "45fd58442e5ea9f2daeaf10032ad2b09dc010b884b93e333f6c162518b254452",
    "q309r6s1.z": "00851d8fb195770ea7af20d5f96b6847b42eb9590b413ae464b056285f6c3562",
    "q309r6s2.z": "4a874da9a9d7a0ca0b63164ee5c4d08ba6a21c36656e06a4fe1b4965c075dae7",
    "q309r6s3.z": "c29c0e0b264166e5383b34725c7d1ae13a7ab8bb81503faacf9aa1a03e7023aa",
    "q309r7s0.z": "62ccb9a4a5183a3b597f1520a53fb7561131647796b7099108b9584570f36b65",
    "q309r7s1.z": "98e536a68181cdf4d001394e880fbb7ab40c1999ae32a51beef57651dfebc744",
    "q309r7s2.z": "4121a915c1e6de617bf9ba223ba28165f707c0a6075bbbf90f242f268d38797e",
    "q309r7s3.z": "707cb7bf3fc2849968d90fcf449276b00e5573fb02958b782774515ac2bd1a22",
    "attest313.json": "c1f86b62c750ce56ca59e266476e76a11c2687ad36c81049e4404dea600c446c",
    "mutations313.json": "1efd1fe72f0745e43540d71943b74a3dfc3ff80c66168dc49f12578cb0e36f4f",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_vertical306_memory.py": "d41f30ab5b0717285a3c6e574564a84a550af282ff49c1d4408ef5bc6c459d30",
    "lab/portable_gpu/dream_packed307.py": "d43f41be4442b5c1b09b5829d952db5b4bb778fdf3640ea0996288c94c34486e",
    "lab/portable_gpu/dream_packed308.cpp": "b5bc89f704e63ba905e1ce5bcd4a256b9ddb6a01a8a018c87e42e602315d1df9",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_packed309.py": "44b65e265302aa1fef25677a2a326d62559c64b293f0d6a97b21368763e572f9",
    "lab/portable_gpu/dream_packed310.py": "9e5bd31dd7d51c309418f2de104f6c238e3ddf51b18565601ee4efeda854323c",
    "lab/portable_gpu/dream_packed311.py": "47fdb1841eb11f0edeff3c700c43bc3eabea4a8189ecad2e4c1be1ac2316cb4a",
    "lab/portable_gpu/dream_packed312.py": "4bed30fe2ff79c620ac2abc66576c83121683076b0271ad0a53e4e33547d2459",
    "lab/portable_gpu/dream_packed313.py": "718fbc9e0d9d4e26889fc239444c7b89d25472a8ff3bfd3698e34173b0d79d24",
    "tests/engine/test_dream_packed.py": "3865a40a092775f802ea47c5a48c6c3a20b8a3d0b96fcd91c478907235d080ec",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = replay.audit(raw)
    refused = json.loads(raw["mutations313.json"])
    need(
        encode(report) + b"\n" == raw[TRIAL]
        and len(set(refused)) == len(refused) == 103
        and {"wrong_worker", "changed_forecast3", "no_reference", "thread8", "kernel11"}
        <= set(refused),
        "unverified proof",
    )
    return parent, {
        **report,
        "cost_usd": json.loads(raw["decision312.json"])["cost_usd"],
    }


def diagnose(results):
    parent, report = results
    equal = report["primary"]["equal"]
    need(
        report["native_calls"] == 37632
        and report["values"] == 18391040
        and report["training_positives"] == 71
        and equal["both_medians"] == 24
        and equal["strict"] == 13
        and not report["advantage"]
        and not any(report[k] for k in ("service", "gpu", "g2", "adopt", "cost_usd")),
        "foreign or overstated result",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_activations_and_independent_native_q8_k_replay",
        "episodes": [
            {
                "design": PINS["plan308.json"],
                "intervention": PINS["sessions313.json"],
                "evidence": PINS["decision310.json"],
                "hypothesis": "decode_coefficients_and_coalesce_signed_integer_sums",
                "outcome": "primary_median_supported_with_many_strict_vetoes",
                "ablation": "native_header_vectorization_block_sums_packed_pairs_cube",
                "unresolved": "compiler_spills_memory_stalls_and_actual_service_latency",
            },
            {
                "design": PINS["prelearn310.md"],
                "intervention": PINS["forecasts311.json"],
                "evidence": PINS["decision312.json"],
                "hypothesis": "separate_continuous_gain_and_strict_risk",
                "outcome": "first_choice_gated_keep_simple_rule_second_action_helps_archived_long_pairs",
                "ablation": "synthetic_18_36_held_families_independent_routes_and_cold_start",
                "unresolved": "rare_strict_wins_on_short_inputs_cross_hardware_and_held_length_transfer",
            },
        ],
        "oracle": PINS["reference309.json"],
        "report": report,
        "forecast_rejected": [
            *parent["forecast_rejected"],
            "native_context_dominance_311",
        ],
        "skip": [*parent["skip"], "repeat_packed309_or_tune_on_its_held_outcomes"],
        "unresolved": parent["unresolved"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": PINS["decision310.json"],
        "training_labels": 252,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "distinguish_memory_traffic_from_arithmetic_on_new_work_before_broader_qualification",
        **p.plan.DENY,
    }


def remember(store, folder):
    return journal.remember(sys.modules[__name__], store, folder)


def next_probe(store, folder, identity, digest):
    return journal.next_probe(sys.modules[__name__], store, folder, identity, digest)
