"""Replay both builds, operand lineage, gate and chronology of the dense screen."""

import json
import re
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_census337_archive as trace
from . import dream_dense_cpu as build
from . import dream_dense_verify as panel
from .dream_match import need

PLAN = "597aff6cb28f69ac98d7197c9df01404651906b4cb6a666785b1322d189103a9"
SOURCE = "a5b8f60114c694efe1aabe11a570d91b14594a2e4cf42b0a37605664284d3949"
PROGRAMS = "2403e77058845f718887627137e29739f60c0422d532635c9f19968c3451c84e"
MODULE = "lab.portable_gpu.dream_dense_worker"
ROOT = Path(__file__).parent
same = panel.same
load = trace.load


def sequence(timed, revision=340):
    for i in range(2):
        for stage in ("stock", "checked", "parent", "exact"):
            yield stage, i, f"wave{revision}-{stage}-{i}"
    if timed:
        for i in range(2):
            yield "timed", i, f"wave{revision}-timed-{i}"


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
            ["-c", build.compiler(), option],
            raw[name + ".monitor"].decode(),
            b"",
        )
        receipt = {
            "unit": build.ir.UNIT,
            "source": source["unit"],
            "binary": binaries["checked" if option == "checked" else "timed"],
            "objects": build.base.native.OBJ_HASH,
            "parent": {
                "unit": "repack.cpp",
                "source": build.base.PARENT,
                "binary": build.base.PARENT_DSO,
                "objects": build.base.native.OBJ_HASH,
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
        sha(raw["plan340.json"]) == PLAN
        and sha(raw["source340.json"]) == SOURCE
        and sha(raw["programs340.json"]) == PROGRAMS,
        "unrecognized study",
    )
    plan = load(raw, "plan340")
    source = load(raw, "source340")
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(plan["binaries"], panel.BINARY)
    same(plan["cases"], panel.CASES)
    same(plan["stress"], panel.SHAPES)
    same(plan["split"], [[0, 1, 2], [3, 4, 5]])
    expected = build.ir.propose(
        load(raw, "lesson339"), load(raw, "attest338"), build.ir.REQUIRES
    )
    same(load(raw, "programs340"), expected)
    same([[p["pairs"], p["columns"]] for p in expected["programs"]], panel.ARMS)
    staged = load(raw, "staged340")
    digest = sha((ROOT / "dream_dense_worker.py").read_bytes())
    need(
        source["staged"] == sha(raw["staged340.json"])
        and source["sandbox"] == sha(raw["record340.py"])
        and source["program"] == sha(build.compiler().encode())
        and source["generator"] == sha((ROOT / "dream_dense_cpu.py").read_bytes())
        and source["flow"] == sha((ROOT / "dream_dense_ir.py").read_bytes())
        and source["programs"] == plan["programs"] == PROGRAMS
        and source["parent_source"] == sha((ROOT / "dream_serving330.py").read_bytes())
        and source["packet"] == sha(raw["packet.json"])
        and source["parent"] == build.base.PARENT
        and source["upstream"] == build.old.PIN
        and plan["source"] == SOURCE
        and plan["worker"] == digest
        and plan["runner"] == sha(raw["launch340.py"]),
        "changed program or launch",
    )
    staged[MODULE.replace(".", "/") + ".py"] = digest
    return plan, sha(encode(staged)), builds(raw, 340, source, panel.BINARY)


def verify_process(
    record, doc, *, stage, index, name, binary, staged, module, worker, protocol
):
    same(sorted(record), ["end", "monitor", "start", "stderr"])
    start, end = record["start"], record["end"]
    ctrl = end["receipt"]
    log = record["stderr"]
    trace.prior._process(
        ctrl,
        name,
        ["-m", module, binary, stage, str(index)],
        record["monitor"],
        log.encode(),
    )
    need(
        sha(encode(doc) + b"\n") == ctrl["stdout"]
        and sha(encode(start) + b"\n") == end["start"]
        and start["source"] == staged
        and start["worker"] == worker
        and start["binary"] == binary
        and start["argv"] == ctrl["argv"]
        and start["mode"] == stage
        and start["protocol"] == protocol
        and type(start["index"]) is int
        and start["index"] == index,
        "unbound dense process",
    )
    need(
        log.count("attach_threadpool: call")
        == log.count("detach_threadpool: call")
        == 1
        and "matches expectation" in log
        and not re.search(
            r"(?i)fatal|error:|failed|traceback|runtime error|abort|sanitizer|invalid (?:argument|value)|mismatch",
            log.replace("set_abort_callback: call\n", ""),
        ),
        "unclean numerical worker",
    )
    return ctrl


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
    checked, held = panel.qualify(sessions, revision=revision)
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
        held,
        {
            "build_ns": build_ns,
            "process_wall_ns": elapsed,
            "workers": len(sessions),
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )


def evidence(raw, timed):
    q, sessions, held, resources = _sessions(
        raw, timed, 340, *preamble(raw), MODULE, PLAN
    )
    results = panel.evaluate(sessions, held) if timed else {}
    return q, results, resources


def quarantine(raw):
    """Only the original positional failure may yield a quarantine receipt.

    Return no performance, selection, training or promotion data.
    """
    q, sessions, held, resources = _sessions(
        raw, True, 340, *preamble(raw), MODULE, PLAN
    )
    _, rows = panel._panels(sessions, held)
    try:
        panel.balanced(rows, 340)
    except ValueError as exc:
        need(
            str(exc) == "unverified CPU experiment (imbalanced schedule)",
            "different invalidation",
        )
    else:
        raise ValueError("unexpected balance")
    counts = panel.census(rows)
    return {
        "preflight": q,
        "resources": resources,
        "slots": counts,
        "required": 3,
        "violations": sum(v != 3 for block in counts for v in block),
        "raw_sha256": sha(
            encode({name: sha(raw[name + ".z"]) for _, _, name in sequence(True)})
        ),
        "witnesses": sha(raw["monitor340.z"]),
        "windows": 1152,
        "verdict": "invalid_imbalanced_schedule",
        "evidence": "correctness_only",
        "timing_labels": 0,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }
