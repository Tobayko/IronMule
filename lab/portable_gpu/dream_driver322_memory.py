"""Preserve an unmeasured intervention and its diagnosed startup failure.

Carry the CPU learning curve forward. Leave the kernel rewards, the policy
and the champion alone. A matched error does not identify a failed syscall.
"""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_offline_record as journal
from . import dream_packed314_memory as prior
from . import dream_trial321 as replay
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "fc87023485fc9640f8284b97d66c56152685463bf456ce9f6d9165c447ab5866"
NAME = "driver322"
FROM = "packed314"
PREDECESSOR = "lesson314.json"
PRIOR_TRIAL = "attest313.json"
TRIAL = "attest321.json"
MODULES = (
    "driver322_memory",
    "offline_record",
    "trial317",
    "startup320",
    "trial321",
    "spans315",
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
        "attest313.json",
        "panels307.json",
        "decision310.json",
        "decision312.json",
    )
}
PINS = {
    "pre315.md": "e8ccbfadcaeb4b7d00241aad08ef47b63467f4ca00bc7e659a7ed92aba267973",
    "pre316.md": "30fcc0bdff81177d7f49611191929692452d014f615fa9cf4de672832956ae44",
    "pre317.md": "a95b6d259712575e1b09a0edd18a0affd020742e95d48568fe06847aaf2ad730",
    "pre318.md": "9e1620658a0f35c66f5f0aa7913d09e63aa510149995a7a9a29469fa2f54be52",
    "pre284.md": "7427a35da9d23b0b5f6fe757d30bf8c717f087b6cf5aae56649018baaaa82271",
    "pre289.md": "94151f53a1f5d15ccf90d8d40bfb0fbfef659ec9db7d21a452446eab53fe2ffd",
    "anchor315.json": "5e82597f2a4a28b3035ead37670763b38a311ad4c357523a0c52f5bb48bd6aec",
    "recover315.json": "0e710167d0728a112346c068c690013ea3ecabd622363ddf3071e0e8c45d48b1",
    "cross315.json": "8e54e3af239ff2d397d6539f031ccf0a9400bab195db1a265a1b4372e0723100",
    "history316.json": "76e72a188ab78be2acd9a467845458a3a01f0a3e9e0a6d957b03b60f15f6d2a2",
    "exposure316.json": "19b0bb116a163b6eccc6c9da2ad7f3d68d0dbbc0228f56fa6fb55418269ad68d",
    "mock317.json": "aee13194ba4926d675ee20e98fd609af044d7ebca695b40fabefd7eb8744fd0f",
    "host317.json": "b7037474399b284e0573fa45148b176d1106e01ee2342f5a2bca46829e9b7808",
    "inventory317.json": "176421c62f1f841a4a36ab96771c0de2d41df1203bde93ee29d7450f948b9fd1",
    "vectors284.json": "5a74494c947ae3b1f88ffe7b2b68d1eee772146a8a14561efa214781df194fcd",
    "pairs284.bin": "07c3e72033a0617ce89cf852da87b212e38b8ad523d099ddec3439f913df54fb",
    "kernels.xz": "ca58f1d7b98bfd4a37f5bc22e2b58db60bd5822a8dcc3b247cd9af060931c225",
    "oracle284.cubin": "9dbe8240d97342ec6be33f79134573418b05ad0cb208dcc595f6fed71613b246",
    "images317.json": "ef9ad2ecb6a5155264c5805167727d2483fff17093d0c034aec40df1b2422cdd",
    "payload318.txt": "ee1192047152e9a7932fb1df6763d1e48045b90837dccb3a53e946a45fefa72a",
    "package318.json": "1bb1ed2f13fc01f8119388875b9198d0d56a25cf0bd3b9e2a4ab32716e56f772",
    "loader318.log": "923aa2b904e403c812571c2214691ea477551a54b0d0fe57cb528b3f3a27a6dd",
    "delivery318.log": "f516736927d5050d8a06959dba23ceddb625bc6f00388fdb90f5187d123d4f23",
    "locks318.log": "bb59fa8e8d4cb426846e8a448b470e9622d8ae957350a55558529c743fd4b377",
    "component318.log": "4e0446adbed367a0a2f33409059a375752e95704317f07bba9ff6deada783cf4",
    "trace319.json": "954af5f81c41a39b9074d3dfcdcb28116e41ca4d0c57c40eb285280cb5667056",
    "faults320.json": "18bd450e72df471736b0e7f1aa1fcc4524eff271314f6c5f655ef8dd1062d624",
    "faults320b.json": "d76d8b08e412792bce914d2d03b9973755cca6c931177b43d10aec373fb33a12",
    "driver320.json": "cd8682ad62cd729bf8fa84db6d9cc106bcaf8207ddc89c2b615f2d2ac5625a7c",
    "structured320.json": "7907212b2e2962c9f41d74d32c6d25c7401685bcb3391bed17e7c009b72091c5",
    "faults320.stdout": "38b67fe25fa6ac95420ebe61011740831dd29f2604b5616abdd547f40d551574",
    "faults320b.stdout": "3341490f3a23bd1a04e7545dc25eaa8299fa1c95d7e53c920f49a1368225e2a9",
    "driver320.stdout": "21d5d14e8797cd2e755cb8082a86d0d93a109f22a83cd54981cda7e304b9e34c",
    "structured320.stdout": "71225afa48bbe31c7a65a70c77b1897b2e8dd09ca9dbb464320b5a321862b21f",
    "lesson314.json": "30d26c81dbd627933315dbaab06d29b8e9ac93d9c00dd84312b3198e5a7d17ef",
    "driver-source320.json": "784b1ad21ab81fc6a94ba94ad1cb6dd05154e6296da9b52e6aea4cdceb0f844f",
    "account_early.json": "0d3fac05d839ef2233b1cb6c5b76643ea4ad74e1a8dad7f14be361724626c8c5",
    "attest321.json": "9b3a3c38113b5f89a0793069e630af72061ae6f718fb340995fdf068fbb49032",
    "mutations321.json": "4b505bb761276b43ab5b48356094687a8e608e341957faeb26962257ccc4444f",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_packed314_memory.py": "e645fae6af571a0708011b89790888584aef9b4237e186a50841cce261cdc2b1",
    "lab/portable_gpu/dream_spans315.py": "5df022401023150f31e51c119a1e929bba37eedf847207cb3e11ff3b1289be38",
    "tests/engine/test_dream_spans315.py": "75967e14712e0adb99710bf0d3395e0790b01014591cdf6261aa1157eff12015",
    "lab/portable_gpu/lease_lifecycle.py": "cd9d2a36258fd891c202549bd6798b093b701e711fca540e99372c0bdf3aedbb",
    "tests/engine/test_lease_lifecycle.py": "445d389412898073a9e087d8b922138f60e96c3f4cbe660ab7b9957ecd28c723",
    "lab/portable_gpu/dream_trial317.py": "a7c17c5da6c2787929a50148216c2ace40cf4fd45e97038f94c9ab5ffb41bcab",
    "lab/portable_gpu/dream_startup320.py": "c5ff526a8b39201abfab9e20c1fca51dd24cd50743ee3318731aca1ca02d3293",
    "lab/portable_gpu/dream_trial321.py": "d750dcffd4a1b9516e774733b5b99f45d7f19eaabb7240aba9c33ce89457dd96",
    "tests/engine/test_dream_startup320.py": "81f8a83d98cba7c66b2732b15e492760071dab442cf925f0d78c12681bccadf9",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = replay.audit(raw)
    tests = json.loads(raw["mutations321.json"])
    need(
        encode(report) + b"\n" == raw[TRIAL]
        and len(tests) == len(set(tests)) == 42
        and {
            "reuse",
            "performance",
            "simulation_as_measurement",
            "missing_confirmation",
            "duration",
        }
        <= set(tests),
        "unverified startup study",
    )
    return parent, report


def diagnose(results):
    parent, report = results
    diagnosis = report["diagnosis"]
    need(
        diagnosis["kind"] == "technical"
        and diagnosis["fault"] == "cuInit"
        and diagnosis["driver_error"] == 304
        and not diagnosis["cause_confirmed"]
        and diagnosis["device_windows"] == diagnosis["performance_training_labels"] == 0
        and report["inference_timings"] is None
        and not any(report[k] for k in ("serving", "g2", "gpu_kernel_executed")),
        "do not score unobserved timing",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_a6000_startup_with_isolated_cpu_diagnostic_controls",
        "episodes": [
            {
                "design": PINS["pre317.md"],
                "intervention": PINS["images317.json"],
                "evidence": PINS["trace319.json"],
                "hypothesis": "wider_header_load_improves_j8",
                "outcome": "untested",
                "ablation": "none_executed",
                "unresolved": "all_kernel_and_service_effects",
            },
            {
                "design": PINS["pre318.md"],
                "intervention": PINS["driver-source320.json"],
                "evidence": PINS["structured320.json"],
                "hypothesis": "driver_startup_failure_before_weights",
                "outcome": "unique_304_match_among_controls_at_cuInit",
                "ablation": "two_interpreters_injected_codes_and_two_no_device_controls",
                "unresolved": "os_operation_driver_permissions_resource_or_other_environment_failure",
            },
        ],
        "report": report,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "repeat_318_or_train_on_its_missing_gpu_labels"],
        "unresolved": [
            *parent["unresolved"],
            "underlying_os_reason_for_driver_init_304",
        ],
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
        "usd": None,
        "reserved_cents": 16,
        "provisional_cents": 4,
        "settlement_snapshot": PINS["account_early.json"],
        "required": "instrumented_isolated_device_boot_before_gpu_work_and_offline_bandwidth_ablation",
        **p.plan.DENY,
    }


def remember(store, folder):
    return journal.remember(sys.modules[__name__], store, folder)


def next_probe(store, folder, identity, digest):
    return journal.next_probe(sys.modules[__name__], store, folder, identity, digest)
