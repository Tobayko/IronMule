"""Learn from a stopped study without falsely assigning a label to any kernel."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bank282_memory as prior
from . import dream_device284_vectors as layouts
from . import dream_device289 as shadow
from . import lease_confirmation as rates
from . import lease_debits as cost
from .dream_match import need

d = shadow.d
check = shadow.verify
p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "298022765aa1fce9e97903c682b9d7d947d7aa75fb0321742721d9902d757b4d"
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
    )
}
PINS = {
    "lesson282.json": "b8aa1987b5a8c90110433e6b3aeb1b92843c64ffbf8645854909722d0115520c",
    "pre283.md": "6cf12c0b83cf5d0e61b937b9576fac2813a8148ef9f96d05474182e9a155b08b",
    "pre284.md": "7427a35da9d23b0b5f6fe757d30bf8c717f087b6cf5aae56649018baaaa82271",
    "pre285.md": "ac79f7bc970bf9f3e8edc9e6e658abbc81c92682039740d63fb2c329b1f6f4da",
    "pre287.md": "aedb0c4c11eb4ad4101a7ebedce6afa2a1766e3e02c1d701f000a7da000c9576",
    "pre289.md": "94151f53a1f5d15ccf90d8d40bfb0fbfef659ec9db7d21a452446eab53fe2ffd",
    "pre290.md": "e09b9287b178a6632d09d49bf157f9f82056259490a8216c8a1ab2c067c8b81e",
    "receipts283.json": "178b0e606b795a769190fcab7f7fd2b116d2271069f183c27b076d6ec9d95cd8",
    "audit283.json": "783760abc436e1dcaacc3f976e7338ceeb2d3b38386b0009ade753a0f1b403cf",
    "binary284.json": "31514f8c9a3494b3cb852708edfaf9490f7d3bd35639ea790bdce74d72f075d8",
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "vectors284.json": "5a74494c947ae3b1f88ffe7b2b68d1eee772146a8a14561efa214781df194fcd",
    "control285.json": "d1d5bdb7da2b1b00c7488e6b0c2be973b5434249fef5773f6abf25dace74eb91",
    "reply285.json": "5ccacd8ec61d5a59b168c4225f0f72878cb414a5c547899c13383624067f934e",
    "mock285.json": "c3b5ffb05e6b6f3fe10cebcdade354c042be947a93c7210b61b0f1ee080ab230",
    "causes290.json": "49c38b54b267e1ca724cf11654ac803bbc8b2fcb55db51b5304ccfd8e8bad32b",
    "attest290.json": "a3b8b362b1f84b18ac186d5cad76a24a2437c451e78cea55371c096fd2378f94",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_bank282_memory.py": "437bd846596809bc663b5bd893919cc91b76ed394cb0259fdd261ec62c4d13fe",
    "lab/portable_gpu/lease_exposure.py": "34210bfc990152f2cca601b3ec614bd5a93b13ad7ac93353a75ba0fa40f548f1",
    "lab/portable_gpu/lease_intervals.py": "624fb8a82ddf535b34be93a8669a1ccb178f9a61d0bbe7af5197f44644cf4689",
    "lab/portable_gpu/dream_device284.py": "84e51e6b0a12a7f4a05d7ea54a11fbff2cb8442e8d640716179a13910df95faf",
    "lab/portable_gpu/dream_device284_host.py": "9c28642a52c48ecc9f61a2bf0198d3311fdb23abbb96ab359784e840ff1ef3b2",
    "lab/portable_gpu/dream_device284_vectors.py": "d8ccd64331c01d061a50c63a75a18ab691175f976f49837c6219f831db92b092",
    "lab/portable_gpu/dream_device285.py": "df365642c63cac70361f289f834c7b9dfc17e6b65de7337c24fbbd33d64257ad",
    "lab/portable_gpu/dream_device285_isolate.py": "9ab2b7d558fd280579e440b336d1f1e131ec7fbc24b6a20402a0409cbb9faad4",
    "lab/portable_gpu/dream_device285_work.py": "fc66283f94392f86386271f2d2e597c7d901484a8894bae21e71f4d6d7312acb",
    "lab/portable_gpu/dream_device286.py": "9d115a35fcc643d82d32947db872e06ccab4b25e8139e562489c38ff8005e6b2",
    "lab/portable_gpu/dream_device289.py": "32adb68d55b78843cad82179316278ff96ca6d0f13fd179cf29f2d4f1a8b18b5",
    "lab/portable_gpu/dream_device289_review.py": "ef13dab4078acd5f25487da04c1b556fc4675425064130f96fe20e614c0b28c3",
    "lab/portable_gpu/lease_confirmation.py": "2b72f283460d8303d72000d03a046bdb539d838047be266895f8fb980b86e096",
    "lab/portable_gpu/lease_debits.py": "3c26dbd075907b71feab25e89f58928bb256449a4b2ab7950f4d420b912d86a6",
    "tests/engine/test_dream_device284.py": "3e028b819307b8c398a8f23426515667aff4945a36edc829a0e48a7c3c552626",
    "tests/engine/test_dream_device289.py": "4383cde9d678da051bc0da80a165709b818b8aaf82579515f6e2391dd058e5bd",
    "tests/engine/test_lease_confirmation.py": "ec89e3931834819aeb8511fecf01aea9191380c72f1f4c9b19cfe94cb91c767c",
    "tests/engine/test_lease_debits.py": "e3f8a2a46ca87e54ec9e8d60b68c4ce1cbb0e91e2295eedeba5585403901e3af",
}


def read(folder):
    return {
        k: source.pinned(folder / k, digest) for k, digest in (PINS | INPUTS).items()
    }


def artifacts(raw, kernels, oracle):
    """Optional offline ELF recheck. Never load the archived bytes as code."""
    import lzma

    w = check.work
    need(sha(kernels) == w.XZ and sha(oracle) == w.driver.ORACLE, "altered images")
    full = lzma.decompress(kernels, memlimit=32 << 20)
    need(len(full) == sum(w.SIZES), "incomplete image set")
    cubes = {}
    offset = 0
    for name, length in zip(d.ARMS, w.SIZES, strict=True):
        cubes[name] = full[offset : offset + length]
        offset += length
    info = d.verify(raw["images280.json"], cubes.__getitem__)
    abi = d.signature(oracle, "oracle_glu", [8, 8])
    binary = json.loads(raw["binary284.json"])
    need(
        info == binary["inputs"] and all(item[0] == abi for item in binary["replay"]),
        "wrong ABI",
    )
    return len(info) + 1


def panels(spec):
    """Replay visible geometry, challenges, routing and held-out construction."""
    history = spec["histograms"]
    need(
        len(history) == 8 and len(spec["panels"]) == 16 and spec["policy"] == d.POLICY,
        "wrong split",
    )
    changes = total = tiles = 0
    for i, record in enumerate(spec["panels"]):
        _, expected, _, table, dst = layouts.panel(i, history[i] if i < 8 else None)
        need({k: record[k] for k in expected} == expected, "incorrect load")
        slots = [v for _, row in layouts.challenge(i, table, dst) for v in row]
        need(
            slots == record["slots"] and len(slots) == len(set(slots)),
            "wrong coordinates",
        )
        shadow.features(record)
        changes += record["split_changes"]
        tiles += record["tiles"]
        total += d.ROWS * len(slots)
    need((changes, total, tiles) == (852, 64512, 2898), "unverified challenges")
    return {
        "panels": len(spec["panels"]),
        "slots": total,
        "split_differences": changes,
        "tiles": tiles,
    }


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting code",
    )

    def parse(name):
        return json.loads(raw[name + ".json"])

    parent = parse("lesson282")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["attest281.json"]
        and not any(parent[k] for k in p.plan.DENY)
        and parent["next"] == "pause",
        "wrong predecessor",
    )
    before = cost.review(**parse("receipts283"))
    need(
        before == parse("audit283")
        and before["analytical_limit_cents"] == 33
        and not before["launch_authorized"]
        and before["ceiling_release_cents"] == 0,
        "coverage changed",
    )
    binary = parse("binary284")
    need(
        PINS["pre284.md"] == binary["policy"] == d.POLICY
        and PINS["pre289.md"] == shadow.PROTOCOL
        and PINS["vectors284.json"] == check.work.SPEC
        and PINS["images280.json"] == d.V280
        and not binary["device"]
        and len(binary["replay"]) == 2
        and binary["replay"][0][0] == binary["replay"][1][0]
        and all(m["status"] == 0 and not m["children"] for _, m in binary["replay"]),
        "unverified offline images",
    )
    c = parse("control285")
    reply = parse("reply285")
    step = reply["step"]
    need(
        c["challenge"] == check.work.PAIRS
        and reply["control"] == PINS["control285.json"]
        and reply["output"] == step["stdout"] == c["expected"]
        and step["status"] == 0
        and not step["children"]
        and step["stderr"] == sha(b"")
        and c["bytes"] == 2424832,
        "unconfirmed CPU reference",
    )
    mock = parse("mock285")
    need(
        mock["simulation_only"]
        and not mock["accepted"]
        and mock["windows"] == check.TIMED
        and mock["calls"] == check.LAUNCHES
        and mock["interfaces"] == 112
        and len(set(mock["detected"])) == 27
        and mock["sandbox"]["seal"] == check.FINAL
        and mock["sandbox"]["start"] == check.FIRST,
        "simulator reported a measured result",
    )
    study = parse("attest290")
    reason = parse("causes290")
    outcome = study["finance"]
    acc = outcome["account"]
    need(
        reason["simulation"]
        and not reason["device_work"]
        and not reason["known_unique_cause"]
        and reason["alternatives"] == rates.compatible()
        and reason["prior"] == study["diagnostics_sha256"]
        and study["pending_lines"] == 5
        and study["validated_no_device_data"]
        and study["worker_receipt"] is None
        and study["root_cause"] is None
        and study["performance_outcome"] is None
        and not study["training_labels"]
        and all(study[k] is False for k in ("g2", "activated", "approved")),
        "outcome fabricated",
    )
    need(
        outcome["verified_shutdown"]
        and outcome["queue_clear"]
        and acc["closed"] == 47
        and not any(
            acc[k]
            for k in (
                "pods",
                "pending",
                "local_pending",
                "current_usd_h",
                "reservation_active",
                "release_cents",
                "safe_cents",
                "launch_authorized",
                "final_invoice",
            )
        )
        and acc["reserve_cents"] == acc["retained_cents"] + acc["estimate_cents"] == 30
        and acc["balance_delta_usd"] == "0.0041066500"
        and not outcome["prepaid_aligned"]
        and acc["billed_ms"] == 0
        and acc["estimate_cents"] == 4
        and acc["seconds"] == 89
        and outcome["independent_idle_s"] == 96,
        "unconfirmed closure or settlement",
    )
    return parent, dict(
        host_bytes=c["bytes"],
        host_pairs=c["bytes"] // 8,
        host_reference_wall_ns=step["elapsed_ns"],
        simulated_windows=check.TIMED,
        simulated_launches=check.LAUNCHES,
        simulated_refusals=len(mock["detected"]),
        compatible_traces=len(reason["alternatives"]),
        finance=outcome,
        **panels(parse("vectors284")),
    )


def diagnose(reports):
    parent, report = reports
    return dict(
        prior=PARENT,
        identity=sha(encode(INPUTS)),
        trial=PINS["attest290.json"],
        level="cpu_witness_mock_and_paid_provisioning_stop",
        report=report,
        episodes=[
            {
                "design": PINS["pre284.md"],
                "source": PINS["binary284.json"],
                "contrasts": PINS["vectors284.json"],
                "observations": PINS["reply285.json"],
                "hypothesis": "pre_activation_pairs_are_reproducible",
                "outcome": "two_CPU_implementations_agree_on_host_cases",
                "counterevidence": "no_device_check",
            },
            {
                "design": PINS["pre285.md"],
                "observations": PINS["mock285.json"],
                "hypothesis": "transport_guards_detect_malformed_windows",
                "outcome": "simulation_only",
            },
            {
                "design": PINS["pre287.md"],
                "observations": PINS["attest290.json"],
                "hypothesis": "packed_reduces_J8_device_time",
                "outcome": "unobserved",
                "failure": "price_confirmation_before_dispatch",
                "cause": None,
                "contrast": PINS["causes290.json"],
                "alternatives": report["compatible_traces"],
            },
            {
                "design": PINS["pre289.md"],
                "hypothesis": "ridge_reduces_regret_on_holdouts",
                "outcome": "no_training_or_test_labels",
                "cost_of_shadow_training_usd": 0,
            },
        ],
        forecast_rejected=parent["forecast_rejected"],
        skip=[
            *parent["skip"],
            "label_kernel_performance_after_preflight_stop_or_identify_unique_unseen_rate",
        ],
        unresolved=parent["unresolved"],
        model_answers=None,
        device_pairs=None,
        isolated_only=True,
        metric_deltas=None,
        training_labels=0,
        cause_confirmed=False,
        measurement_qualified=False,
        device_execution=False,
        advisory_only=True,
        max_proposals=0,
        next="pause",
        usd=None,
        cash_delta_usd="0.0041066500",
        reserved_ceiling_cents=30,
        required="new_independent_hypothesis_and_verified_cover_before_device_evidence",
        **p.plan.DENY,
    )


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "device291_memory",
        "device284",
        "device284_vectors",
        "device284_host",
        "device285",
        "device285_work",
        "device285_isolate",
        "device286",
        "device289",
        "device289_review",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "bank282_lesson")
        proof = p.plan.record(db, "bank282_evidence")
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
        for key in ("device291_evidence", "device291_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "device291_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "device291_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["attest290.json"] and encode(identity) == encode(INPUTS),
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
