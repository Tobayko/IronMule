"""Verify the frozen SM86 activity and numerical challenge without executing code."""

import json

from ironmule._experience_store import encode, sha

from . import dream_slots464_design as study
from . import dream_slots464_repair as repair
from .dream_match import need

tr, proof, pre = study.tr, study.proof, study.pre
same, gen = study.same, study.gen


def inspection(job, key, program, index, mode, design):
    size, wanted, stats = study.expected(design, key, index, mode)
    answer = job["worker"]["stdout"]
    bad = mode in design["mutations"]
    if "diagnostic" in job:
        blob = job["diagnostic"].encode("ascii")
        need(
            bad
            and blob.startswith(b"rejected ")
            and blob.endswith(b"\n")
            and len(blob) == job["size"] < 256
            and sha(blob) == answer,
            "unknown failure",
        )
        return {"error": blob.split()[1].decode("ascii"), "arithmetic": False}
    need(
        job["size"] == size + tr.contract.extent(program)
        and proof.digest(job["actual"])
        and job["expected"] == wanted
        and type(job["mismatches"]) is int,
        "wrong answer extent",
    )
    report = study.unpack(job["trace"], program)
    need(job["batch"] == sha(report) and proof.digest(answer), "trace digest")
    if bad:
        need(
            job["actual"] != wanted
            and 0 < job["mismatches"] <= size // 4
            and type(job["first"]) is int
            and 0 <= job["first"] < size // 4,
            "undetected semantic error",
        )
    else:
        need(
            job["actual"] == wanted and job["first"] is None and not job["mismatches"],
            "wrong output bits",
        )
        if index == 4:
            need(
                sha(tr.contract.marker(8)[1] + report) == answer,
                "stress reply mismatch",
            )
    activity = tr.activity(report, key, program, stats)
    return {
        "error": "numeric" if bad else None,
        "arithmetic": True,
        "values": size // 4,
        "trace": sha(report),
        "details": activity,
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
        same(
            [
                job[x]
                for x in ("tag", "arm", "index", "code", "mode", "freeze", "binary")
            ],
            [tag, key, idx, sha(blob), mode, reference, binary],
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


def summarize(arm, volumes, program, ptx):
    need(sorted(volumes) == list(range(5)), "missing sweep")
    panel = volumes[4]
    main = [volumes[i] for i in range(4)]
    total = sum(x["values"] for x in main)
    extra = {x["details"]["extra_words_per_cta"] for x in volumes.values()}
    need(len(extra) == 1 and total == ptx["values"] == 443392, "challenge mismatch")
    extra = next(iter(extra))
    counters = {
        name: sum(row["details"]["stats"][name] for row in main)
        for name in tr.ptx.COUNTERS
    }
    for key in tr.ptx.COUNTERS[:-2]:
        expected = ptx["counters"][key]
        if key == "payload_words":
            expected += extra * counters["blocks"]
        need(counters[key] == expected, "PTX and SM86 mismatch " + key)
    for part in main:
        same(part["details"]["issue_after_wait"], panel["details"]["issue_after_wait"])

    def counts(k):
        return [v["details"][k] for v in (*main, panel)]

    return {
        "arm": arm,
        "parent": gen.ancestor(arm),
        "period": tr.period(arm),
        "sites": len(program.entries),
        "fused": total,
        "descriptor_values": panel["values"],
        "warp_sites": counts("warp_sites"),
        "loop_sites": counts("reduction"),
        "active_sites": counts("active_sites"),
        "masks": counts("mask"),
        "header_late": panel["details"]["issue_after_wait"],
        "strict": extra == 0,
        "extra_words_per_cta": extra,
        "traces": [volumes[i]["trace"] for i in range(5)],
        "main": counters,
        "stress": panel["details"]["stats"],
    }


def docs(raw):
    bundle = json.loads(proof.text(raw["attest464.z"], 2 << 20))
    need(
        type(bundle) is dict
        and set(bundle)
        == {"freeze", "compile", "built", "steps", "monitors", "resume"},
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
        arm: summarize(arm, values, programs[arm], results["programs"][arm])
        for arm, values in data.items()
    }
    workers = len(ledger.elapsed)
    need(
        workers == len(ledger.workers) == 90 + len(probes)
        and set(ledger.monitors) == set(ledger.elapsed),
        "incomplete supervisor evidence",
    )
    return {
        "repaired": evidence["resume"]["freeze"]["repair"]["logic"],
        "interrupted": 1,
        "retried_successes": 0,
        "programs": arms,
        "workers": workers,
        "last": last,
        "parts": len(arms) * 4,
        "fused": sum(row["fused"] for row in arms.values()),
        "descriptors": spec["descriptors"]["cases"] * len(arms),
        "markers": {k: x["values"] for k, x in markers.items()},
        "faults": bad,
        "missed_predictions": [k for k, x in bad.items() if not x["forecast_exact"]],
        "vetoed": [k for k, x in arms.items() if not x["strict"]],
        "cpu_worker_elapsed": sum(ledger.elapsed.values()),
        "device_execution": False,
        "service": False,
        "throughput": None,
        "adopt": False,
        "g2": False,
    }
