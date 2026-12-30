"""Independent, offline review of the retired single-use SM86 readiness study.

No module loading, device calls, provider access, proposal or model update.
A matched diagnostic is evidence for an error code, not for its underlying
cause. Exclude failures before execution from timing and utility labels.
"""

import json
import lzma
from decimal import Decimal

from ironmule._experience_store import encode, sha

from . import dream_device291_memory as original
from . import dream_startup320 as faults
from . import dream_trial317 as candidate
from . import lease_confirmation as rates
from . import lease_lifecycle as cash
from .dream_match import need

d = original.d
EMPTY = sha(b"")
NANO = 1_000_000_000


def catalog(raw):
    """Check all six entry points and the separate oracle without executing them."""
    manifest = raw["inventory317.json"]
    candidate.binding(manifest)
    plan = json.loads(manifest)
    prior = original.check.work
    need(
        sha(raw["images317.json"]) == plan["images"]
        and sha(raw["kernels.xz"]) == plan["xz"]
        and sha(raw["pre284.md"]) == d.POLICY
        and sha(raw["pre289.md"]) == plan["plan"]
        and sha(raw["pre317.md"]) == plan["policy"]
        and sha(raw["vectors284.json"]) == prior.SPEC
        and sha(raw["pairs284.bin"]) == prior.PAIRS
        and sha(raw["oracle284.cubin"]) == prior.driver.ORACLE,
        "unbound probe inputs",
    )
    table = json.loads(raw["images317.json"])
    need(
        table["policy"] == plan["policy"]
        and table["v280"] == d.V280
        and set(table["images"]) == set(candidate.JOBS),
        "wrong image table",
    )
    full = lzma.decompress(raw["kernels.xz"], memlimit=32 << 20)
    at = 0
    info = {}
    for job, size, regs, shared in zip(
        candidate.JOBS, plan["size"], candidate.REGISTERS, candidate.SHARED, strict=True
    ):
        image = full[at : at + size]
        at += size
        expected = table["images"][job]
        widths = [
            w
            for w, _ in d.args(
                "routed" if job == "routed" else "packed", 2, (16, 32, 48, 64, 80, 96)
            )
        ]
        meta = d.signature(image, expected["section"][6:], widths)
        need(
            meta["image"] == expected["image"]
            and meta["code"] == expected["code"]
            and meta["registers"] == regs == expected["registers"],
            "wrong kernel",
        )
        info[job] = {**meta, "dynamic": shared}
    info["oracle"] = d.signature(raw["oracle284.cubin"], "oracle_glu", [8, 8])
    need(
        at == len(full) and sha(encode(info)) == plan["modules"],
        "wrong loaded inventory",
    )
    spec = json.loads(raw["vectors284.json"])
    geometry = original.panels(spec)
    fetch = json.loads(raw["loader318.log"])
    need(
        fetch["segments"] == 18
        and fetch["bytes"] == 2 * d.BANK
        and 0 < fetch["elapsed_ns"] < 32 * NANO
        and fetch["banks"] == {k: v["sha"] for k, v in spec["weights"].items()},
        "missing local download proof",
    )
    return {
        "geometry": geometry,
        "images": len(info),
        "modules": plan["modules"],
        "local_weight_bytes": fetch["bytes"],
        "local_transfer_ns": fetch["elapsed_ns"],
    }


def clock_review(trace, package):
    """Replay the rate latch and keep transfer, process and shutdown clocks nested."""
    flow, doc, retired = trace["transfer"], trace["receipt"], trace["retired"]
    need(
        trace["schema"] == "ironmule.redacted-start/1"
        and trace["private_device_omitted"] is True
        and trace["challenge_matched"] is True
        and trace["retry_authorized"] is False
        and trace["performance_labels"] == 0
        and trace["validation"] == "technical_exit_rejected"
        and retired["guard"] == flow["guard"] == "a6000-v318"
        and retired["rate"] == 0.69
        and retired["charge_cents"] == 4
        and retired["reserve_cents"] == 16
        and retired["idle"] - retired["start"] == 98
        and retired["verified"] - retired["start"] == retired["gross_sec"] == 91,
        "unsafe lease record",
    )
    samples = ()
    for i, (index, elapsed, wall, offset, rate, decision) in enumerate(
        trace["rate_samples"], 1
    ):
        need(
            type(index) is int
            and index == i
            and type(offset) is int
            and offset == trace["rate_samples"][0][3],
            "wrong observation",
        )
        samples += (
            rates.Sample(
                elapsed, wall, offset + wall, offset + elapsed, True, True, True, rate
            ),
        )
        state = rates.read_step(samples, 690000)
        need(
            state is not rates.Step.FAIL and state.name == decision,
            "invalid rate history",
        )
    need(
        len(samples) == 8
        and rates.read_step(samples, 690000) is rates.Step.PAIR
        and samples[-1].booking_age_ns + flow["elapsed_ns"]
        < retired["gross_sec"] * NANO,
        "incomplete confirmation",
    )
    need(
        flow["job_status"] == 3
        and flow["payload"] == package["sha"]
        and flow["bytes_uploaded"] == package["bytes"] == 820129
        and flow["size"] == 495
        and flow["serving_authorized"] is flow["g2"] is False
        and 47 <= flow["remote_s"] <= 107
        and doc["schema"] == "ironmule.pod-device/1"
        and doc["error"] == "ValueError"
        and doc["error_digest"] == sha(b"unsafe driver")
        and doc["phase"] == "isolation"
        and doc["adopted"] is doc["service"] is False
        and set(doc)
        == {
            "adopted",
            "before",
            "duration_ns",
            "error",
            "error_digest",
            "phase",
            "probe",
            "schema",
            "service",
        },
        "different attempt",
    )
    card = doc["before"]
    need(
        type(card["active"]) is int
        and type(card["in_use_mib"]) is int
        and card["name"] == "NVIDIA RTX A6000"
        and card["sm"] == "8.6"
        and card["active"] == 0
        and card["driver"] == "595.112.07"
        and card["memory_mib"] == 49140
        and 0 <= card["in_use_mib"] < 2048,
        "wrong device",
    )
    probe = doc["probe"]
    need(
        type(probe["rc"]) is int
        and probe["rc"] == 1
        and probe["stdout"] == EMPTY
        and 0 < probe["peak_kib"] < 2048 * 1024
        and 0 < probe["diagnostic_bytes"] < 16384
        and 0 < probe["elapsed_ns"] < 12 * NANO
        and probe["elapsed_ns"]
        < doc["duration_ns"]
        < flow["job_ns"]
        < flow["elapsed_ns"]
        < 160 * NANO,
        "clock or boundary",
    )
    return {
        "rate_reads": len(samples),
        "usd_per_hour_micros": samples[-1].micros_per_hour,
        "gross_s": retired["gross_sec"],
        "independent_idle_s": retired["idle"] - retired["start"],
        "probe_ns": probe["elapsed_ns"],
        "pod_other_ns": doc["duration_ns"] - probe["elapsed_ns"],
        "remote_setup_and_poll_ns": flow["job_ns"] - doc["duration_ns"],
        "transport_other_ns": flow["elapsed_ns"] - flow["job_ns"],
    }


def _local(record):
    proof = record["proof"]
    need(
        proof["children"] == []
        and proof["status"] == 0
        and proof["stderr"] == EMPTY
        and proof["stdout"] == sha(record["pipe"])
        and encode(json.loads(record["pipe"])) == encode(record["results"])
        and 0 < proof["elapsed_ns"] < 120 * NANO,
        "interrupted control",
    )
    return record["results"]


def classify(probe, samples):
    """Resolve only a unique match to a sealed, fully observed local control."""
    need(
        type(probe["rc"]) is int
        and probe["rc"] == 1
        and probe["stdout"] == EMPTY
        and 0 < probe["diagnostic_bytes"] < 16384,
        "not a clean rejection",
    )
    matches = [
        p["code"]
        for p in samples
        if p["bytes"] == probe["diagnostic_bytes"] and p["stderr"] == probe["stderr"]
    ]
    code = matches[0] if len(matches) == 1 else None
    return {
        "driver_error": code,
        "fault": "cuInit" if code else None,
        "kind": "technical",
        "qualified": False,
        "cause_confirmed": False,
        "performance_training_labels": 0,
        "device_windows": 0,
        "next": "require_instrumented_device_preflight"
        if code
        else "preserve_ambiguity",
        "retry": False,
    }


def evidence(trace, mock, system, structured, archive):
    need(
        mock["simulation_only"] is True
        and mock["accepted"] is False
        and (mock["calls"], mock["windows"], mock["interfaces"]) == (42368, 5280, 112)
        and mock["sandbox"]["seal"] == original.check.FINAL
        and mock["sandbox"]["start"] == original.check.FIRST
        and len(set(mock["detected"])) == len(mock["detected"]) == 30
        and {"mismatch_" + name for name in (*candidate.JOBS, "oracle")}
        <= set(mock["detected"]),
        "incomplete host controls",
    )
    controls = []
    for number, record in enumerate(system):
        obj = _local(record)
        need(
            not obj["release"]
            and obj["python"] == ([3, 13, 5] if number == 0 else [3, 11, 18]),
            "unknown interpreter",
        )
        if number < 2:
            need(
                obj["simulation_only"] is True
                and [r["code"] for r in obj["probes"]] == [304, 803, 804, 802, 999],
                "missing injected faults",
            )
            controls.extend(obj["probes"])
        else:
            need(
                obj["gpu"] is False
                and [r["tmp"] for r in obj["probes"]] == ["/nonexistent", "/tmp"]
                and all(
                    v["diagnostic"] == "RuntimeError: cuInit failed with 100"
                    for v in obj["probes"]
                ),
                "wrong local driver",
            )
            controls.extend({**r, "code": 100} for r in obj["probes"])
    checked = _local(structured)
    need(
        len(system) == 3
        and checked["gpu"] is checked["release"] is False
        and [r["code"] for r in checked["probes"]] == [100, 304, 803, 804, 802, 999],
        "control count",
    )
    for x in checked["probes"]:
        code = x["code"]
        binding = sha(str(code).encode())
        verdict = faults.failure(
            binding, 1, d.encode(x["proof"]) + b"\n", b"", archive=archive
        )
        need(
            x["test"] is (code != 100)
            and verdict["phase"] == "init"
            and verdict["issue"] == ["driver", "cuInit", code]
            and encode(x["outcome"]) == encode(verdict),
            "wrong failure attribution",
        )
    finding = classify(trace["receipt"]["probe"], controls)
    need(
        finding["driver_error"] == 304
        and checked["probes"][1]["name"][0] == "CUDA_ERROR_OPERATING_SYSTEM",
        "unknown startup fault",
    )
    return {
        **finding,
        "local_controls": len(controls),
        "structured_controls": len(checked["probes"]),
        "simulated_windows": mock["windows"],
        "simulated_calls": mock["calls"],
    }


def audit(raw):
    def item(name):
        return json.loads(raw[name + ".json"])

    def host(name):
        return {**item(name), "pipe": raw[name + ".stdout"]}

    trace = item("trace319")
    budget = cash.review(**item("history316"))
    need(
        encode(budget) + b"\n" == raw["exposure316.json"]
        and budget["analytical_limit_cents"] == 16
        and not budget["launch_authorized"],
        "unverified limit",
    )
    experiment = clock_review(trace, item("package318"))
    # The sealed receipt binds all fields, including the private closing balance.
    bill = item("account_early")
    prior = item("history316")["sweeps"]
    origin = item("driver-source320")
    need(
        bill["schema"] == "ironmule.closed-318/1"
        and bill["closed"] == 48
        and bill["seconds"] == experiment["gross_s"]
        and bill["reserve_cents"] == 16
        and bill["estimate_cents"] == trace["retired"]["charge_cents"]
        and sha(raw["account_early.json"])
        == "0d3fac05d839ef2233b1cb6c5b76643ea4ad74e1a8dad7f14be361724626c8c5"
        and len(prior) == 2
        and all(
            Decimal(bill["balance_delta_usd"]) + Decimal(bill["balance_usd"])
            == Decimal(row["account"]["balance_usd"])
            for row in prior
        )
        and bill["current_usd_h"]
        == bill["pods"]
        == bill["safe_cents"]
        == bill["pending"]
        == bill["billed_ms"]
        == bill["local_pending"]
        == bill["release_cents"]
        == 0
        and bill["reservation_active"]
        is bill["launch_authorized"]
        is bill["final_invoice"]
        is False
        and bill["continuation_protected_cents"]
        == budget["continuation_covered_cents"] + 16
        and bill["historical_protection_cents"] == budget["initial_history_cents"],
        "incorrect accounting snapshot",
    )
    second = origin["verified_probe"]
    need(
        origin["lib"]
        == "db145da485aa101c8a99c8304825703540c8ee94ae4548a230dc8d45402523d9"
        and origin["cuda_visible_devices"] == -1
        and origin["uid_in_namespace"] == 65534
        and second["status"] == 0
        and second["stderr"] == EMPTY
        and second["children"] == []
        and second["stdout"] == sha(raw["structured320.stdout"])
        and second["monitor"] != item("structured320")["proof"]["monitor"],
        "different driver or single control",
    )
    programs = catalog(raw)
    summary = evidence(
        trace,
        item("mock317"),
        [host(k) for k in ("faults320", "faults320b", "driver320")],
        host("structured320"),
        sha(raw["kernels.xz"]),
    )
    return {
        "schema": "ironmule.driver-lesson/1",
        "driver": trace["receipt"]["before"]["driver"],
        "local_excerpt": item("attest313")["model"],
        "plan": candidate.PLAN,
        "preflight": experiment,
        "programs": programs,
        "diagnosis": summary,
        "response": trace["transfer"]["sha256"],
        "prior_budget": sha(raw["exposure316.json"]),
        "serving": False,
        "g2": False,
        "inference_timings": None,
        "gpu_kernel_executed": False,
        "no_second_booking": True,
    }
