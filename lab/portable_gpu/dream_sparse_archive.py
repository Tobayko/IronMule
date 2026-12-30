"""Verify the program, chronology, two builds and preflight before using a sparse label."""

import json
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_census337_archive as trace
from . import dream_sparse_cpu as build
from . import dream_sparse_verify as panel
from .dream_dense_archive import sequence as _sequence
from .dream_dense_archive import verify_process
from .dream_match import need

PLAN = "a71c29df914fe4f3784dccd35bb6204d300f8333ce0bbc43499d64b20004989c"
SOURCE = "7e3a53196525cfe7d8bb425e384d01568aa8d32416c355ede087d756bd9eb2f6"
PROGRAMS = "ba6df1213802be1b8d7724f19d36f0f0d1cddb145a3a79b76ce2cd93ad978b44"
MODULE = "lab.portable_gpu.dream_sparse_worker"
ROOT = Path(__file__).parent
same = panel.same
load = trace.load


def sequence(timed, revision=350):
    return _sequence(timed, revision)


def builds(raw, label, source, binaries):
    cost = 0
    for option in ("checked", "release"):
        name = f"build{label}-{option}"
        descriptor = load(raw, name)
        control = descriptor["control"]
        same(descriptor["sanitizer"], option == "checked")
        need(
            descriptor["source"] == sha(raw[f"source{label}.json"]), "different source"
        )
        trace.prior._process(
            control,
            name,
            ["-c", build.PROGRAM, option],
            raw[name + ".monitor"].decode(),
            b"",
        )
        receipt = {
            "unit": build.UNIT,
            "source": source["unit"],
            "binary": binaries["checked" if option == "checked" else "timed"],
            "objects": build.builder.native.OBJ_HASH,
            "parent": {
                "unit": "repack.cpp",
                "source": build.builder.PARENT,
                "binary": build.builder.PARENT_DSO,
                "objects": build.builder.native.OBJ_HASH,
            },
            "linked": trace.OBJECT,
        }
        same(descriptor["receipt"], receipt)
        need(
            sha((json.dumps(receipt) + "\n").encode()) == control["stdout"],
            "changed compiler output",
        )
        cost += control["elapsed_ns"]
    return cost


def preamble(raw):
    need(
        sha(raw["plan350.json"]) == PLAN
        and sha(raw["source350.json"]) == SOURCE
        and sha(raw["programs350.json"]) == PROGRAMS,
        "unrecognized study",
    )
    plan = load(raw, "plan350")
    source = load(raw, "source350")
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(plan["binaries"], panel.BINARY)
    same(plan["cases"], panel.CASES)
    same(plan["stress"], list(range(1, 8)))
    same(plan["split"], [[0, 1, 2], [3, 4, 5]])
    expected = build.ir.propose(load(raw, "attest338"), build.ir.ISA)
    same(load(raw, "programs350"), expected)
    same(plan["spec"], sha(raw["pre350.md"]))
    same(plan["watcher"], sha(raw["gate350.py"]))
    same(source["quants"], build.ir.QUANTS)
    staged = load(raw, "staged350")
    digest = sha((ROOT / "dream_sparse_worker.py").read_bytes())
    need(
        source["staged"] == sha(raw["staged350.json"])
        and source["sandbox"] == sha(raw["record350.py"])
        and source["program"] == sha(build.PROGRAM.encode())
        and source["generator"] == sha((ROOT / "dream_sparse_cpu.py").read_bytes())
        and source["flow"] == sha((ROOT / "dream_sparse_ir.py").read_bytes())
        and source["programs"] == plan["programs"] == PROGRAMS
        and source["parent_source"] == sha((ROOT / "dream_serving330.py").read_bytes())
        and source["packet"] == sha(raw["packet.json"])
        and source["parent"] == build.builder.PARENT
        and source["upstream"] == build.builder.native.CPU
        and plan["source"] == SOURCE
        and plan["worker"] == digest
        and plan["runner"] == sha(raw["launch350.py"]),
        "changed program or launch",
    )
    staged[MODULE.replace(".", "/") + ".py"] = digest
    return plan, sha(encode(staged)), builds(raw, 350, source, panel.BINARY)


def _sessions(raw, timed, revision, plan, staged, build_ns, module, protocol):
    metadata = panel.delivery.unpack(raw[f"monitor{revision}.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(timed, revision)))
    sessions, seen, original = {}, set(), {}
    last, last_utc, elapsed = plan["stamp"], 0, 0
    for stage, index, name in sequence(timed, revision):
        record = metadata[name]
        start, end = record["start"], record["end"]
        doc = panel.delivery.unpack(raw[name + ".z"])
        ctrl = verify_process(
            record,
            doc,
            stage=stage,
            index=index,
            name=name,
            binary=panel.BINARY[stage],
            staged=staged,
            module=module,
            worker=plan["worker"],
            protocol=protocol,
        )
        need(ctrl["monitor"] not in seen, "reused receipt")
        seen.add(ctrl["monitor"])
        first = (
            doc["synthetic"][0]["records"][0][0]
            if doc["synthetic"]
            else doc["panels"][0]["live"]["run"][0]
        )
        final = doc["panels"][-1]
        stop = (
            final["probes"][-1]["records"][-1][1]
            if final["probes"]
            else final["live"]["run"][1]
        )
        stamp = datetime.fromisoformat(start["utc"])
        need(
            panel.check.number(start["start"])
            and panel.check.number(end["end"])
            and stamp.tzinfo is not None
            and stamp.timestamp() > last_utc
            and last < start["start"] < first <= stop < end["end"]
            and end["end"] - start["start"] >= ctrl["elapsed_ns"],
            "overlap or clock failure",
        )
        if stage == "timed":
            clearance = load(raw, f"qualified{revision}")
            need(
                start["qualified"] == sha(raw[f"qualified{revision}.json"])
                and max(x["end"]["end"] for x in original.values())
                < clearance["stamp"]
                < start["start"],
                "missing preflight gate",
            )
        else:
            need(start["qualified"] is None, "impossible gate")
            original[name] = record
        last, last_utc = end["end"], stamp.timestamp()
        elapsed += ctrl["elapsed_ns"]
        sessions[stage, index] = doc
    checked, upstream, held = panel.qualify(sessions)
    qualification = {
        "protocol": protocol,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    if timed:
        same(
            load(raw, f"qualified{revision}"),
            dict(qualification, stamp=clearance["stamp"]),
        )
    return (
        qualification,
        sessions,
        (upstream, held),
        {
            "build_ns": build_ns,
            "process_wall_ns": elapsed,
            "workers": len(sessions),
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )


def evidence(raw, timed):
    q, sessions, held, resources = _sessions(
        raw, timed, 350, *preamble(raw), MODULE, PLAN
    )
    results = panel.evaluate(sessions, *held) if timed else {}
    return q, results, resources
