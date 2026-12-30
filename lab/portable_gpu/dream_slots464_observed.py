"""Verify the strict lane and retain separately attributed rejected traces."""

import json

from ironmule._experience_store import encode, sha

from . import dream_slots464_veto as veto
from .dream_match import need

strict, repair, study = veto.strict, veto.repair, veto.study
tr, proof, pre = study.tr, study.proof, study.pre
same, gen = study.same, study.gen


def inspection(job, key, program, index, mode, design):
    rejected = key in veto.BLOCKED
    need(job.get("diagnostic_only", False) is rejected, "wrong verification lane")
    try:
        regular = strict.inspection(job, key, program, index, mode, design)
    except ValueError as exc:
        if not (rejected and "counter leads" in str(exc)):
            raise
    else:
        need(
            not rejected or not regular["arithmetic"],
            "unexpected lead on rejected input",
        )
        return regular
    # The strict comparison always fails first. Only the exact negative
    # signature permits accounting for the remaining diagnostic fields.
    size, _, required = study.expected(design, key, index, mode)
    need(required["leads"] == 7 * required["blocks"], "lost positive control")
    expected = {**required, "leads": 3 * required["blocks"]}
    report = study.unpack(job["trace"], program)
    details = tr.activity(report, key, program, expected)
    return {
        "error": "numeric" if mode in design["mutations"] else None,
        "arithmetic": True,
        "values": size // 4,
        "trace": sha(report),
        "details": details,
        "veto": "overlap-order",
    }


def summarize(arm, volumes, program, ptx, profile):
    blocks = ptx["counters"]["blocks"]
    expected = ptx["counters"]["leads"]
    need(expected == blocks * profile["issued"], "lost logical commits")
    physical = profile["committed"] * blocks
    blocked = profile["rejected"]
    need(
        blocked == (expected > physical) == (arm in veto.BLOCKED)
        and all(
            (v.get("veto") == "overlap-order") == blocked for v in volumes.values()
        ),
        "unobserved deficit",
    )
    target = (
        ptx
        if not blocked
        else {
            "values": ptx["values"],
            "counters": {**ptx["counters"], "leads": physical},
        }
    )
    result = strict.summarize(arm, volumes, program, target)
    need(result["main"]["leads"] == physical, "lead discrepancy")
    return {
        **result,
        "strict": result["strict"] and not blocked,
        "issued_before_read": profile["issued"],
        "committed_before_read": profile["committed"],
        "overlap_veto": blocked,
        "diagnostic_only": blocked,
        "ptx_leads": expected,
        "missing_commit_count": expected - physical,
    }


def observe(raw, docs, programs, probes, spec, ledger, last):
    steps = docs["steps"]
    reference = sha(encode(docs["freeze"]))
    binary = docs["built"]["binary"]
    data = {k: {} for k in gen.ARMS}
    adverse = {}
    numerical = []
    markers = {}
    jobs = study.tags(programs, probes)
    for job, (tag, key, idx, blob, mode) in zip(steps, jobs, strict=True):
        if tag == "arithxj8p2":
            reference, binary, last = repair.check(raw, docs, ledger, last, programs)
        if tag == "arithpj8x4":
            last = veto.check(raw, docs, ledger, last, programs)
        rejected = key in veto.BLOCKED
        context = docs["diagnostic"]
        built = context["built"]["binary"] if rejected else binary
        anchor = sha(encode(context["freeze"])) if "session" in job else None
        if tag not in spec["order"][:3]:
            need(anchor == job["session"], "session mismatch")
        else:
            need(anchor is None, "replayed marker")
        same(
            [
                job[x]
                for x in ("tag", "arm", "index", "code", "mode", "freeze", "binary")
            ],
            [tag, key, idx, sha(blob), mode, anchor if rejected else reference, built],
        )
        record = job["worker"]
        need(
            proof.digest(record["stdout"]) and type(job["size"]) is int,
            "unbound sample",
        )
        args = [pre.EXE, str(idx)] + (["probe"] if mode in probes else [])
        elapsed = ledger.accept(record, tag, args, record["stdout"])
        last = study.interval(job, last, elapsed)
        value = inspection(job, key, programs[key], idx, mode, spec)
        if mode in probes:
            expected = probes[mode][0]["reason"]
            error = value["error"]
            need(bool(error), "successful bad program")
            if value["arithmetic"]:
                numerical.append((key, idx, value["trace"]))
            adverse[mode] = {
                "reason": error,
                "predicted": expected,
                "forecast_exact": error == expected,
                "same_opcodes": probes[mode][0]["same_opcodes"],
                "first": job.get("first"),
                "mismatches": job.get("mismatches"),
            }
        elif mode == "marker":
            markers[key] = value
        else:
            need(idx not in data[key], "duplicated part")
            data[key][idx] = value
    need(
        len(steps) == 84 + len(probes)
        and list(adverse) == list(probes)
        and tuple(markers) == pre.SAMPLES,
        "missing samples",
    )
    need(
        len(numerical) >= 2
        and all(trace == data[key][idx]["trace"] for key, idx, trace in numerical),
        "trace-changing numerical fault",
    )
    return last, data, markers, adverse


def docs(raw):
    bundle = json.loads(proof.text(raw["attest464.z"], 2 << 20))
    need(
        type(bundle) is dict
        and set(bundle)
        == {"freeze", "compile", "built", "steps", "monitors", "resume", "diagnostic"},
        "unexpected fields",
    )
    return bundle


def replay(raw):
    programs, probes, spec = study.plan(raw)
    evidence = docs(raw)
    results = study.get(raw, "result463")
    freeze = evidence["freeze"]
    same(freeze["design"], spec)
    start = freeze["t"]
    need(proof.index(start) and start > results["last"], "overlapping PTX stage")
    ledger = pre.controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in evidence["monitors"].items()}
    )
    end = study.compiler(raw, evidence, ledger, start)
    last, data, markers, bad = observe(
        raw, evidence, programs, probes, spec, ledger, end
    )
    arms = {
        arm: summarize(
            arm,
            values,
            programs[arm],
            results["programs"][arm],
            evidence["diagnostic"]["freeze"]["study"]["order"][arm],
        )
        for arm, values in data.items()
    }
    workers = len(ledger.elapsed)
    need(
        workers == len(ledger.workers) == 93 + len(probes)
        and set(ledger.monitors) == set(ledger.elapsed),
        "incomplete supervisor evidence",
    )
    return {
        "repaired": evidence["resume"]["freeze"]["repair"]["logic"],
        "interrupted": 2,
        "strict_rejection": "arithpj8x4",
        "blocked": list(veto.BLOCKED),
        "retried_successes": 0,
        "programs": arms,
        "workers": workers,
        "last": last,
        "parts": len(arms) * 4,
        "fused": sum(row["fused"] for row in arms.values()),
        "descriptors": spec["descriptors"]["cases"] * len(arms),
        "markers": {k: x["values"] for k, x in markers.items()},
        "faults": bad,
        "regular_values": sum(
            row["fused"] for row in arms.values() if not row["diagnostic_only"]
        ),
        "diagnostic_values": sum(
            row["fused"] for row in arms.values() if row["diagnostic_only"]
        ),
        "missed_predictions": [k for k, x in bad.items() if not x["forecast_exact"]],
        "vetoed": [k for k, x in arms.items() if not x["strict"]],
        "cpu_worker_elapsed": sum(ledger.elapsed.values()),
        "device_execution": False,
        "service": False,
        "throughput": None,
        "adopt": False,
        "g2": False,
    }
