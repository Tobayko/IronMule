"""Independent receipts for an in-engine candidate chosen on separate data."""

from datetime import datetime

from ironmule._experience_store import encode, sha

from . import dream_dense_archive as prior
from . import dream_dense_live_verify as live
from . import dream_dense_progress as calibration
from .dream_match import need

PLAN = "c2d3094ba0a0855ea231f8a6479cc4267891425038d626431e410a4acd20e40c"
MODULE = "lab.portable_gpu.dream_dense_live"
load = prior.load
same = prior.same
unpack = live.serve.unpack


def sequence(timed):
    for part in range(len(live.PARTS)):
        for stage in ("stock", "checked", "parent", "exact"):
            yield stage, part, f"wave345-{stage}-{part}"
    if timed:
        for index in range(live.ROUNDS * len(live.PARTS)):
            yield "timed", index, f"wave345-timed-{index}"


def design(raw):
    need(sha(raw["plan345.json"]) == PLAN, "unknown transfer study")
    plan = load(raw, "plan345")
    same(load(raw, "attest344"), calibration.report(raw))
    last = unpack(raw["monitor342.z"])
    need(
        max(r["end"]["end"] for r in last.values()) < plan["stamp"]
        and plan["prior"] == calibration.screen.PLAN
        and plan["decision"] == sha(raw["route343.json"])
        and load(raw, "route343")["program"] == plan["arm"] == live.ARM
        and plan["analysis"] == sha(raw["decision343.json"])
        and plan["score"] == sha(raw["scores342.json"])
        and plan["pre"] == sha(raw["pre345.md"])
        and plan["source"] == prior.SOURCE
        and plan["runner"] == sha(raw["launch345.py"])
        and plan["sandbox"] == sha(raw["record345.py"]),
        "changed proposal",
    )
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(plan["cases"], live.CASES)
    same(plan["split"], live.PARTS)
    same(plan["binaries"], live.matrix.BINARY)
    same(
        plan["schedule"],
        [[live.schedule("timed", i, j) for i in range(16)] for j in range(3)],
    )
    share = load(raw, "attest338")["groups"]["55"]["scenario"]["dense_2048_8192"][
        "max_wall_fraction"
    ]
    same(
        plan["prediction"],
        share
        * load(raw, "scores342")["traces"][str(live.ARM)]["cases"][0]["saved"][
            "median"
        ],
    )
    staged = load(raw, "staged340")
    for module, tag in (
        (prior.MODULE, 340),
        (calibration.screen.MODULE, 342),
        (MODULE, 345),
    ):
        digest = load(raw, "plan" + str(tag))["worker"]
        need(
            sha((prior.ROOT / (module.split(".")[-1] + ".py")).read_bytes()) == digest,
            "changed trial code",
        )
        staged[module.replace(".", "/") + ".py"] = digest
    used = {
        item["prompt"]
        for version in (340, 342)
        for i in range(2)
        for panel in unpack(raw[f"wave{version}-stock-{i}.z"])["panels"]
        for item in panel["inputs"]
    }
    need(len(used) == 20, "unknown calibration set")
    return plan, sha(encode(staged)), used


def evidence(raw, timed):
    plan, staged, used = design(raw)
    metadata = unpack(raw["monitor345.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(timed)))
    sessions, seen, original = {}, set(), {}
    last, last_utc, elapsed = plan["stamp"], 0, 0
    preflight = 0
    for stage, index, name in sequence(timed):
        record = metadata[name]
        start, end = record["start"], record["end"]
        doc = unpack(raw[name + ".z"])
        ctrl = prior.verify_process(
            record,
            doc,
            stage=stage,
            index=index,
            name=name,
            binary=live.matrix.BINARY[stage],
            staged=staged,
            module=MODULE,
            worker=plan["worker"],
            protocol=PLAN,
        )
        need(ctrl["monitor"] not in seen, "reused receipt")
        seen.add(ctrl["monitor"])
        first = doc["panels"][0]["records"][0]["wave"]["run"][0]
        stop = doc["panels"][-1]["records"][-1]["wave"]["run"][1]
        stamp = datetime.fromisoformat(start["utc"])
        need(
            live.check.number(start["start"])
            and live.check.number(end["end"])
            and stamp.tzinfo is not None
            and stamp.timestamp() > last_utc
            and last < start["start"] < first < stop < end["end"]
            and end["end"] - start["start"] >= ctrl["elapsed_ns"],
            "invalid live chronology",
        )
        if stage == "timed":
            clearance = load(raw, "qualified345")
            need(
                start["qualified"] == sha(raw["qualified345.json"])
                and max(x["end"]["end"] for x in original.values())
                < clearance["stamp"]
                < start["start"],
                "missing live qualification",
            )
        else:
            need(start["qualified"] is None, "unverifiable preflight")
            original[name] = record
            preflight += ctrl["elapsed_ns"]
        last, last_utc = end["end"], stamp.timestamp()
        elapsed += ctrl["elapsed_ns"]
        sessions[stage, index] = doc
    checked, upstream, packets = live.qualify(sessions, used)
    need(
        checked["weights"] == load(raw, "scores342")["checked"]["weights"]
        and checked["prefills"] == 44
        and checked["input_tokens"] == 3131,
        "unexpected projection",
    )
    qualification = {
        "protocol": PLAN,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    results = []
    if timed:
        same(clearance, qualification | {"stamp": clearance["stamp"]})
        results = live.evaluate(sessions, upstream, packets)
    return (
        qualification,
        results,
        {
            "process_wall_ns": elapsed,
            "preflight_ns": preflight,
            "workers": len(sessions),
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )
