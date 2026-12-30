"""Receipt and qualification boundary for a fixed, serial, cold-engine crossover."""

from datetime import datetime

from ironmule._experience_store import encode, sha

from . import dream_dense_archive as prior
from .dream_match import need

same = prior.same
load = prior.load


def sequence(timed, revision, live):
    for part in range(len(live.PARTS)):
        for stage in ("stock", "checked", "parent", "exact"):
            yield stage, part, f"wave{revision}-{stage}-{part}"
    if timed:
        for i in range(len(live.PARTS) * live.ROUNDS):
            yield "timed", i, f"wave{revision}-timed-{i}"


def sessions(raw, timed, *, revision, live, module, design, staged, envelope):
    """Require one complete process per assignment. Keep all failed later gates."""
    plan = load(raw, f"plan{revision}")
    need(sha(raw[f"plan{revision}.json"]) == design, "unrecognized engine plan")
    same(plan["sequence"], [v[2] for v in sequence(True, revision, live)])
    metadata = live.unpack(raw[f"monitor{revision}.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(timed, revision, live)))
    sessions, original = {}, {}
    seen = set()
    last, last_utc, elapsed = plan["stamp"], 0, 0
    preflight = 0
    clearance = None
    for stage, index, name in sequence(timed, revision, live):
        record = metadata[name]
        start, end = record["start"], record["end"]
        doc = live.unpack(raw[name + ".z"])
        ctrl = prior.verify_process(
            record,
            doc,
            stage=stage,
            index=index,
            name=name,
            binary=live.BINARY[stage],
            staged=staged,
            module=module,
            worker=plan["worker"],
            protocol=design,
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
            "invalid chronology",
        )
        if stage == "timed":
            clearance = load(raw, f"qualified{revision}")
            need(
                start["qualified"] == sha(raw[f"qualified{revision}.json"])
                and live.check.number(clearance["stamp"])
                and max(x["end"]["end"] for x in original.values())
                < clearance["stamp"]
                < start["start"],
                "missing numerical gate",
            )
        else:
            need(start["qualified"] is None, "unverifiable preflight")
            original[name] = record
            preflight += ctrl["elapsed_ns"]
        last, last_utc = end["end"], stamp.timestamp()
        elapsed += ctrl["elapsed_ns"]
        sessions[stage, index] = doc
    checked, upstream, guards = live.qualify(sessions, envelope)
    qualification = {
        "protocol": design,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    results = []
    if timed:
        same(clearance, qualification | {"stamp": clearance["stamp"]})
        results = live.evaluate(sessions, upstream, guards)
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
