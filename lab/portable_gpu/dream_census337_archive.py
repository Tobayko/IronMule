"""Verify the sealed CPU census without executing a worker or a generated object."""

import json
import re
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_census336 as build
from . import dream_census337_check as panel
from . import dream_serving332 as prior
from .dream_match import need

PLAN = "af81c933dd65fe2f478ef88d8c9d29c022a7ebd9679e7dae9b90a1a2e7768510"
SOURCE = "461fe0a49c632c63ef650f5b0224307ef53d94c511b7a07b22c7053b51d321f3"
MODULE = "lab.portable_gpu.dream_census336_worker"
OBJECT = "e7cab2c94b4da4f2c67aa9ab3bfe214b20609953d5ccb515c0664fc61f9d3157"
ROOT = Path(__file__).parent
load = prior.load
same = panel.same


def sequence(timed):
    for i in range(5):
        for stage in ("stock", "checked", "parent"):
            yield stage, i, f"wave336-{stage}-{i}"
    if timed:
        for i in (0, 3, 1, 2, 4):
            yield "timed", i, f"wave336-timed-{i}"


def preamble(raw):
    need(
        sha(raw["plan336.json"]) == PLAN and sha(raw["source336.json"]) == SOURCE,
        "unknown plan",
    )
    plan = load(raw, "plan336")
    source = load(raw, "source336")
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(plan["cases"], panel.CASES)
    same(plan["split"], panel.SPLIT)
    same(plan["observer"], panel.SCHEDULE["timed"])
    same(plan["binaries"], panel.BINARY)
    staged = load(raw, "staged336")
    worker = sha((ROOT / "dream_census336_worker.py").read_bytes())
    need(
        source["staged"] == sha(raw["staged336.json"])
        and source["sandbox"] == sha(raw["record336.py"])
        and source["program"] == sha(build.PROGRAM.encode())
        and source["generator"] == sha((ROOT / "dream_census336.py").read_bytes())
        and source["parent_source"] == sha((ROOT / "dream_serving330.py").read_bytes())
        and source["packet"] == sha(raw["packet.json"])
        and source["upstream"] == build.native.CPU
        and source["parent"] == build.PARENT
        and plan["source"] == SOURCE
        and plan["runner"] == sha(raw["launch336.py"])
        and plan["worker"] == worker,
        "unbound build, runner or worker",
    )
    staged[MODULE.replace(".", "/") + ".py"] = worker
    elapsed = 0
    for option in ("checked", "release"):
        name = "build336-" + option
        item = load(raw, name)
        control = item["control"]
        same(item["sanitizer"], option == "checked")
        need(item["source"] == SOURCE, "unbound build")
        prior._process(
            control,
            name,
            ["-c", build.PROGRAM, option],
            raw[name + ".monitor"].decode(),
            b"",
        )
        receipt = {
            "unit": "ggml-cpu.c",
            "source": source["unit"],
            "binary": panel.BINARY["checked" if option == "checked" else "timed"],
            "objects": build.native.OBJ_HASH,
            "parent": {
                "unit": "repack.cpp",
                "source": build.PARENT,
                "binary": panel.BINARY["parent"],
                "objects": build.native.OBJ_HASH,
            },
            "linked": OBJECT,
        }
        same(item["receipt"], receipt)
        need(
            sha((json.dumps(receipt) + "\n").encode()) == control["stdout"],
            "unbound compiler",
        )
        elapsed += control["elapsed_ns"]
    return plan, sha(encode(staged)), elapsed


def evidence(raw, timed):
    plan, staged, build_ns = preamble(raw)
    metadata = panel.unpack(raw["monitor337.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(timed)))
    sessions, seen, original = {}, set(), {}
    last, last_utc, elapsed = plan["stamp"], 0, 0
    for stage, index, name in sequence(timed):
        record = metadata[name]
        same(sorted(record), ["end", "monitor", "start", "stderr"])
        start, end = record["start"], record["end"]
        binary = panel.BINARY[stage]
        ctrl = end["receipt"]
        output = raw[name + ".z"]
        doc = panel.unpack(output)
        log = record["stderr"]
        prior._process(
            ctrl,
            name,
            ["-m", MODULE, binary, stage, str(index)],
            record["monitor"],
            log.encode(),
        )
        need(
            sha(output) == ctrl["stdout"]
            and sha(encode(start) + b"\n") == end["start"]
            and ctrl["monitor"] not in seen
            and start["source"] == staged
            and start["worker"] == plan["worker"]
            and start["binary"] == binary
            and start["argv"] == ctrl["argv"]
            and start["mode"] == stage
            and start["protocol"] == PLAN
            and type(start["index"]) is int
            and start["index"] == index,
            "unbound process",
        )
        seen.add(ctrl["monitor"])
        need(
            log.count("attach_threadpool: call")
            == log.count("detach_threadpool: call")
            == 1
            and "matches expectation" in log
            and not re.search(
                r"(?i)fatal|error:|failed|traceback|runtime error|abort|sanitizer|invalid (?:argument|value)|mismatch",
                log.replace("set_abort_callback: call\n", ""),
            ),
            "runtime fault",
        )
        stamp = datetime.fromisoformat(start["utc"])
        need(
            panel.check.number(start["start"])
            and panel.check.number(end["end"])
            and stamp.tzinfo is not None
            and stamp.timestamp() > last_utc
            and last < start["start"] < doc["groups"][0]["preparation"][0]
            and doc["groups"][-1]["records"][-1]["run"][1] < end["end"]
            and end["end"] - start["start"] >= ctrl["elapsed_ns"],
            "overlap or clock failure",
        )
        if stage == "timed":
            clearance = load(raw, "qualified336")
            need(
                start["qualified"] == sha(raw["qualified336.json"])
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
    checked, traces, parent = panel.qualify(sessions)
    qualification = {
        "protocol": PLAN,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    results = {}
    if timed:
        same(load(raw, "qualified336"), dict(qualification, stamp=clearance["stamp"]))
        for i in range(len(panel.SPLIT)):
            results.update(
                panel.panel(
                    sessions["timed", i], "timed", i, sessions["stock", i], traces
                )
            )
    return (
        qualification,
        parent,
        results,
        {
            "build_ns": build_ns,
            "process_wall_ns": elapsed,
            "workers": len(sessions),
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )
