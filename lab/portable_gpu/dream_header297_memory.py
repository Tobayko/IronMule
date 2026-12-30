"""Remember a verified load reduction without assuming any hardware timing."""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_device291_memory as prior
from . import dream_header296 as replay
from . import dream_offline_record as journal
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = replay.plan.PRIOR
NAME = "header297"
FROM = "device291"
PREDECESSOR = "lesson291.json"
PRIOR_TRIAL = "attest290.json"
TRIAL = "attest296.json"
MODULES = (
    "header297_memory",
    "offline_record",
    "header292",
    "header293",
    "header294",
    "header295",
    "header296",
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
    )
}
PINS = {
    "policy292.json": "aead6b704d3fd0a897213b8d34c111b1371f1c512aaecb4426a42da98098e42e",
    "monitors296.json": "f9a52b1541d1189a19019f4df05d643382c429403e2893a5902994e1bb99fc65",
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "entry-scalar.z": "b5356a4e21b8183b144cbba3784b8d05bbb89ae30b79d22a9483e040301d9adb",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "entry-packed.z": "572382272df23278b69203b6e94569c136be2dfe515692197338a7caacaec39b",
    "physical294.json": "79705174be8f8ea3d35d8a9f80c8292467343a33ee3032e783185b0467dfbe38",
    "sessions296.json": "0f6d271a4bb878fac332223da5dd70c71de16d50fb4d83a41bcb7dc35d297be8",
    "entry-wide.z": "419cba5947b4d24ce264ca6c9d3590c735489c8315c513243e09976dd950ce4e",
    "stock293.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
    "pre294.md": "3575ee13e8355e913f95a9954cef4c5b0d3e81314ab93449be53e53d71b3caf7",
    "sass-packed.z": "15d7a2b038e0af126f936a0b89e0c302afeeec1cb85ebb2f450e48def657873e",
    "expected278.json": "0be7a31da587cee0802c01c41784cf27983e633d9c323ea3061070bc823ab0ad",
    "pre292.md": "b058e1544ac9fc8d42f46d9b1b91ec8a883d431af05c18ba1fe0de40284f5c03",
    "generated295.z": "a7695e0be0ed22005ca272e03ee8553e77b258ed628becd3486f5034599eaec7",
    "sass-peer.z": "8cbb8b61035555fa2807e7bfa9ec6eca5240d8f5951b1cc8d4c15de85f749bdd",
    "entry-permuted.z": "fd9ae85d375078be384d3edc21df552defa0aba0239b5886246869dd67e6783e",
    "lesson291.json": "7010628da8ef3ff590dd55e4845cc3bcdb8b73c4b8aa55246dbbd66fb9050f04",
    "entry-expanded.z": "4bb20de0edbd5d2a76713e9cac696642c1c4a4f6f6be3111d0ac292bbf35d790",
    "images294.json": "162e6589e2011820f6fa4028a39f01ec5d22337746a0d6a53af4d583d2ff77b5",
    "policy274.json": "e4004f0538ecbb4ea122b238b14ebbce28800ec0ecf682a3358d651429f3c62d",
    "sass-wide.z": "e05faf5427190a2e8aa022b7d1d13b5a79c22b5f814396c3aa967221074d5546",
    "entry-peer.z": "94b6c8408ef86f56cc0f51b783ef4da42cc88ab0e775e7543f32f898a3cd5dad",
    "assembly295.z": "6658151849963877e51c59129f38a1f850b709eaba95e60ac520b674fa867401",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "sass-scalar.z": "685d48a080bb2044df08b744b9fd290717b5dbacbbcb6fe6accee10d7c74297d",
    "mutations296.json": "d7bbdea48d1fc4bdec9691fe8116cb84e6c2698537bc7404e354cbcd88580390",
    "signatures296.json": "3423ade929858b611395ec3bed6840ef9232917b3a8d51831f9720060c1df8f9",
    "attest296.json": "1cb44f9c5c43f7b2f57933f5b246866a69b81b3c7bd68465114ec3e9ef4155f2",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_device291_memory.py": "c91c8a9722d9b9c739c497408baa6b3f7db95d4607672d028e19f96308591820",
    "lab/portable_gpu/dream_header292.py": "87d228fdfd25adb64c0d528cfb129565c01c7d7315108117433cae39f1096f1f",
    "lab/portable_gpu/dream_header293.py": "216180e3a54cd1315b17323dcae9e480491dfa41617ff6ed211b33a588f4531e",
    "lab/portable_gpu/dream_header294.py": "3de47f7d35382a98fb09365bfb17d45795a56851be9bfa1b2f6bca7808df14be",
    "lab/portable_gpu/dream_header295.py": "137dfbce3174f8ae10fb4696e7cba41570ffb94dfe811d0e734c7550c59a5fed",
    "lab/portable_gpu/dream_header296.py": "6986e1df9fb3c160fd0aefbcf0482781558fa81f7b47ff718ab5230f5fba2795",
    "lab/portable_gpu/dream_offline_record.py": "6b5dbefa7c0f4100b1fb15c9e998c12fba0d72843d4546b604f0bf6547ee9088",
    "tests/engine/test_dream_header292.py": "edb6c9f8bfd6fc9adc875b03577e20fce7c0fc3537d21e925c7f5f52eae94f32",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = replay.audit(raw)
    refused = json.loads(raw["mutations296.json"])
    need(
        report == json.loads(raw[TRIAL])
        and len(refused) == 133
        and all("source_bit_" + str(i) in refused for i in range(96))
        and all(
            k in refused
            for k in (
                "peer_alignment",
                "peer_peer_mask",
                "wide_short",
                "scalar_accumulator",
            )
        ),
        "unverified proof",
    )
    return parent, report


def diagnose(results):
    parent, report = results
    paths = report["static"]
    need(
        paths["wide"]["read_widths"] == [16]
        and paths["peer"]["read_widths"] == [8]
        and paths["peer"]["shuffles"] == 2
        and report["arithmetic"]["values"] == 663552
        and report["performance_ns"] is None
        and not any(
            report[k]
            for k in ("activation", "service", "gpu_run", "g2", "new_cost_usd")
        ),
        "no device label",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "machine_structure_and_host_equivalence_only",
        "episodes": [
            {
                "design": PINS["policy292.json"],
                "intervention": replay.SEAL["begin293.json"],
                "evidence": PINS["physical294.json"],
                "hypothesis": "fewer_physical_header_load_sites",
                "outcome": "observed_all_three",
                "ablation": "direct_scalar_4_to_wide_1_to_peer_1_with_two_shuffles",
                "unresolved": "cache_DRAM_and_wall_time",
            },
            {
                "design": PINS["generated295.z"],
                "evidence": PINS[TRIAL],
                "hypothesis": "same_header_products",
                "outcome": "exact_CXX20_projection_against_predecessor_72_panels",
                "unresolved": "real_pointers_GLU_and_full_model",
            },
        ],
        "report": report,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_cache_hits_or_time_from_header_site_and_sector_counts",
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
        "required": "measure_real_J8_dispatch_and_ordered_latency_only_after_cost_and_device_controls",
        **p.plan.DENY,
    }


def remember(store, folder):
    return journal.remember(sys.modules[__name__], store, folder)


def next_probe(store, folder, identity, digest):
    return journal.next_probe(sys.modules[__name__], store, folder, identity, digest)
