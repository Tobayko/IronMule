"""Verify the frozen SM86 activity and numerical challenge without executing code."""

import json
import re

from ironmule._experience_store import encode, sha

from . import dream_fragments475_design as study
from .dream_match import need

tr, proof, pre = study.tr, study.proof, study.pre
same, gen = study.same, study.gen


def inspection(job, key, program, index, mode, design, witness):
    size, wanted, stats = study.expected(design, key, index, mode)
    answer = job["worker"]["stdout"]
    bad = mode in design["mutations"]
    if "diagnostic" in job:
        blob = job["diagnostic"].encode("ascii")
        need(
            bad
            and re.fullmatch(
                rb"rejected [a-z0-9-]+ sample=-?[0-9]+ cta=-?[0-9]+ pc=-?[0-9]+ t=-?[0-9]+ line=[0-9]+\n",
                blob,
            )
            is not None
            and len(blob) == job["size"] < 256
            and sha(blob) == answer,
            "unknown failure",
        )
        return {"error": blob.split()[1].decode("ascii"), "arithmetic": False}
    need(
        job["size"] == size + tr.contract.extent(program) + len(witness)
        and job["routes"] == sha(witness)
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
                sha(tr.contract.marker(16)[1] + report + witness) == answer,
                "stress reply mismatch",
            )
    activity = tr.activity(report, key, program, stats)
    return {
        "error": "numeric" if bad else None,
        "arithmetic": True,
        "values": size // 4,
        "trace": sha(report),
        "route": sha(witness),
        "details": activity,
    }


def observe(docs, programs, probes, spec, ledger, last, routes):
    steps = docs["steps"]
    reference = sha(encode(docs["freeze"]))
    binary = docs["built"]["binary"]
    data = {k: {} for k in spec["measure"]}
    adverse = {}
    numerical = []
    markers = {}
    jobs = study.tags(programs, probes, spec)
    for job, (tag, key, idx, blob, mode) in zip(steps, jobs, strict=True):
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
        value = inspection(
            job,
            key,
            programs[key],
            idx,
            mode,
            spec,
            b"" if "diagnostic" in job else routes[job["routes"]],
        )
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
        len(steps) == len(spec["order"]) == 4 + 5 * len(data) + len(probes)
        and list(adverse) == list(probes)
        and tuple(markers) == study.CALIBRATION,
        "missing samples",
    )
    need(
        len(numerical) >= 4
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
    need(len(extra) == 1 and total == ptx["values"] == 835584, "challenge mismatch")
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
        need(
            part["details"]["header_after_wait"] * panel["details"]["stats"]["blocks"]
            == panel["details"]["header_after_wait"]
            * part["details"]["stats"]["blocks"],
            "header timing",
        )

    def counts(k):
        return [v["details"][k] for v in (*main, panel)]

    return {
        "arm": arm,
        "parent": tr.ancestor(arm),
        "period": tr.period(arm),
        "sites": len(program.entries),
        "fused": total,
        "descriptor_values": panel["values"],
        "warp_sites": counts("active_warp_sites"),
        "loop_sites": counts("reduction_warp_sites"),
        "active_sites": counts("observed_sites"),
        "masks": counts("mask"),
        "header_late": panel["details"]["header_after_wait"],
        "strict": extra == 0 and arm != tr.SPILL,
        "private_access": arm == tr.SPILL,
        "private_stores": counts("private_stores"),
        "private_loads": counts("private_loads"),
        "extra_words_per_cta": extra,
        "traces": [volumes[i]["trace"] for i in range(5)],
        "main": counters,
        "stress": panel["details"]["stats"],
    }


def prior(raw, programs, spec):
    archive, inputs = study.parents(raw)
    docs, _, ref = inputs
    need(ref["oracle"]["16"] == spec["spec"]["main"], "different oracle")
    table = {}
    evidence = study.get(archive, "attest446")["programs"]
    for k in gen.PARENTS:
        samples = {}
        p = programs[k]
        for i in range(5):
            n, token, counts = study.expected(spec, k, i, None)
            trace = tr.contract.inflate(
                docs[f"trace-m{k}a{i}.z"], tr.contract.extent(p)
            )
            job = study.get(docs, f"step-m{k}a{i}")
            need(
                sha(trace) == job["tail"]
                and token == job["observed"]
                and job["bytes"] == n + len(trace),
                "unmatched parent trace",
            )
            samples[i] = {
                "values": n // 4,
                "trace": sha(trace),
                "details": tr.activity(trace, k, p, counts),
            }
        t = evidence[k]
        same(
            [
                sum(samples[i]["details"][field] for i in range(4))
                for field in ("active_warp_sites", "reduction_warp_sites")
            ],
            [t["active_warp_sites"], t["reduction_warp_sites"]],
        )
        need(
            t["counts_match"]
            and t["stress"]["stats"] == samples[4]["details"]["stats"],
            "parent veto",
        )
        table[k] = samples
    return table


def docs(raw):
    bundle = json.loads(proof.text(raw["attest475.z"], 2 << 20))
    need(
        type(bundle) is dict
        and set(bundle) == {"freeze", "compile", "built", "steps", "monitors"},
        "unexpected fields",
    )
    return bundle


def replay(raw):
    programs, probes, spec = study.plan(raw)
    evidence = docs(raw)
    results = study.get(raw, "result474")
    freeze = evidence["freeze"]
    same(freeze["design"], spec)
    start = freeze["t"]
    need(proof.index(start) and start > results["last"], "overlapping PTX stage")
    ledger = pre.controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in evidence["monitors"].items()}
    )
    end = study.compiler(raw, evidence, ledger, start)
    routes = study.routes.unpack(raw["routes475.z"], evidence["steps"])
    last, data, markers, bad = observe(
        evidence, programs, probes, spec, ledger, end, routes
    )
    witnesses = {}
    for k, records in data.items():
        names = {v["route"] for v in records.values()}
        if k in markers:
            names.add(markers[k]["route"])
        need(len(names) == 1, "unequal dynamic operands")
        witnesses[k] = study.routes.check(
            routes[names.pop()],
            programs[k],
            k,
            records[4]["details"]["extra_words_per_cta"],
        )
    owners = {k: d["owner"] for k, d in spec["inputs_by_arm"].items()}
    common = prior(raw, programs, spec)
    need(not set(data).intersection(common), "double replay")
    data.update(common)
    need(set(data) == set(owners.values()), "missing representatives")
    arms = {}
    for k, root in owners.items():
        ref = (
            results["programs"][k]
            if k in gen.ARMS
            else {
                "values": 835584,
                "counters": study.get(raw, "attest446")["programs"][k]["counters"],
            }
        )
        arms[k] = {"owner": root, **summarize(k, data[root], programs[k], ref)}
    workers = len(ledger.elapsed)
    need(
        workers == len(ledger.workers) == 31 + 5 * len(spec["measure"])
        and set(ledger.monitors) == set(ledger.elapsed),
        "incomplete supervisor evidence",
    )
    return {
        "programs": arms,
        "witnesses": witnesses,
        "workers": workers,
        "last": last,
        "distinct_new": len(spec["measure"]),
        "executed": spec["measure"],
        "parts": len(spec["measure"]) * 4,
        "fused": sum(arms[k]["fused"] for k in spec["measure"]),
        "descriptors": spec["descriptors"]["cases"] * len(spec["measure"]),
        "markers": {k: x["values"] for k, x in markers.items()},
        "faults": bad,
        "missed_predictions": [k for k, x in bad.items() if not x["forecast_exact"]],
        "vetoed": [k for k in gen.ARMS if not arms[k]["strict"]],
        "cpu_worker_elapsed": sum(ledger.elapsed.values()),
        "device_execution": False,
        "service": False,
        "throughput": None,
        "adopt": False,
        "g2": False,
    }
