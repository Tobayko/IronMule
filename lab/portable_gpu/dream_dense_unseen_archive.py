"""Bind prediction, fresh forward-only measurements and complete outcomes."""

from datetime import datetime

from ironmule._experience_store import encode, sha

from . import dream_dense_live_archive as preceding
from . import dream_dense_unseen as check
from .dream_match import need

PLAN = "9ce4b7b68a1f6a995d0a5d8b8a25fe58ab46d37ca30ea2ec09c7fa2657915a52"
MODULE = "lab.portable_gpu.dream_dense_forward"
same = check.same
unpack = check.unpack
load = preceding.load
prior = preceding.prior
bound = check.tournament.bounded


def sequence(timed):
    for i in range(4):
        for stage in ("stock", "checked", "parent", "exact"):
            yield stage, i, f"wave348-{stage}-{i}"
    if timed:
        for i in range(4):
            yield "timed", i, f"wave348-timed-{i}"


def design(raw):
    need(sha(raw["plan348.json"]) == PLAN, "unknown forward study")
    plan = load(raw, "plan348")
    same(plan["widths"], check.WIDTHS)
    same(plan["binaries"], check.panel.BINARY)
    same(plan["split"], check.SPLIT)
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(plan["comparison"], check.tournament.METHODS)
    for name, digest in plan["frozen"].items():
        need(sha((prior.ROOT / name).read_bytes()) == digest, "analysis changed")
    need(
        plan["pre"] == sha(raw["pre348.md"])
        and plan["runner"] == sha(raw["launch348.py"])
        and plan["sandbox"] == sha(raw["record348.py"])
        and plan["source"] == prior.SOURCE
        and plan["analysis"] == sha(raw["attest344.json"])
        and plan["prior"] == bound.calibration.screen.PLAN
        and plan["state"] == sha(raw["state348.json"])
        and plan["prediction"] == sha(raw["prediction348.json"]),
        "unknown state or worker",
    )
    seed = bound.restore(raw)
    same(load(raw, "state348"), seed.model(True, True).state())
    roster = bound.roster(seed, check.check.identity("stock"), list(check.WIDTHS))
    same(roster, load(raw, "prediction348"))
    staged = load(raw, "staged340")
    for module, tag in (
        (prior.MODULE, 340),
        (bound.calibration.screen.MODULE, 342),
        (preceding.MODULE, 345),
        (MODULE, 348),
    ):
        digest = load(raw, "plan" + str(tag))["worker"]
        need(
            sha((prior.ROOT / (module.split(".")[-1] + ".py")).read_bytes()) == digest,
            "changed trial code",
        )
        staged[module.replace(".", "/") + ".py"] = digest
    return plan, sha(encode(staged)), seed, roster


def evidence(raw, timed):
    plan, staged, seed, roster = design(raw)
    live, _, resource = preceding.evidence(raw, True)
    same(load(raw, "receipts345"), {"criteria": live, "resources": resource})
    scheduled = unpack(raw["monitor345.z"])
    need(
        load(raw, "plan345")["stamp"]
        < plan["stamp"]
        < load(raw, "qualified345")["stamp"],
        "post-hoc selection",
    )
    used = {
        item["prompt"]
        for version, parts in ((340, 2), (342, 2), (345, 6))
        for i in range(parts)
        for panel in unpack(raw[f"wave{version}-stock-{i}.z"])["panels"]
        for item in panel["inputs"]
    }
    need(len(used) == 88, "changed training or test manifest")
    metadata = unpack(raw["monitor348.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(timed)))
    sessions, seen, original = {}, set(), {}
    last = max(r["end"]["end"] for r in scheduled.values())
    last_utc = 0
    elapsed = 0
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
            binary=check.panel.BINARY[stage],
            staged=staged,
            module=MODULE,
            worker=plan["worker"],
            protocol=PLAN,
        )
        need(ctrl["monitor"] not in seen, "reused receipt")
        seen.add(ctrl["monitor"])
        first = doc["panels"][0]["live"]["run"][0]
        final = doc["panels"][-1]
        stop = (
            final["probes"][-1]["records"][-1][1]
            if final["probes"]
            else final["live"]["run"][1]
        )
        stamp = datetime.fromisoformat(start["utc"])
        need(
            check.check.number(start["start"])
            and check.check.number(end["end"])
            and stamp.tzinfo is not None
            and stamp.timestamp() > last_utc
            and last < start["start"] < first < stop < end["end"]
            and end["end"] - start["start"] >= ctrl["elapsed_ns"],
            "invalid chronology",
        )
        if stage == "timed":
            clearance = load(raw, "qualified348")
            need(
                start["qualified"] == sha(raw["qualified348.json"])
                and max(x["end"]["end"] for x in original.values())
                < clearance["stamp"]
                < start["start"],
                "missing preflight qualification",
            )
        else:
            need(start["qualified"] is None, "invalid preflight")
            original[name] = record
            preflight += ctrl["elapsed_ns"]
        last, last_utc = end["end"], stamp.timestamp()
        elapsed += ctrl["elapsed_ns"]
        sessions[stage, index] = doc
    checked, ref, held = check.qualify(sessions, used)
    need(checked["weights"] == live["checked"]["weights"], "different model weights")
    qualification = {
        "protocol": PLAN,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    results = None
    if timed:
        same(clearance, qualification | {"stamp": clearance["stamp"]})
        results = check.evaluate(sessions, ref, held)
    return (
        qualification,
        results,
        {
            "process_wall_ns": elapsed,
            "preflight_ns": preflight,
            "workers": len(sessions),
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
        seed,
        roster,
    )


def score(raw):
    q, (catalog, results), usage, seed, roster = evidence(raw, True)
    study, paths = check.tournament.replay(seed, roster, results)
    usage.update(
        measured_wall_ns=sum(r.elapsed for r in results.values()),
        measured_cpu_ns=sum(
            sum(d["cpu"]) for row in catalog for d in row["directions"]
        ),
        windows=len(catalog) * 6,
        outputs_tested=48 * q["checked"]["outputs_per_program"],
    )
    need(usage["windows"] == 2304, "incomplete assessment")
    programs = {}
    for arm in range(1, 9):
        group = [v for v in catalog if v["program"] == arm]
        programs[str(arm)] = check.observations.aggregate(group)
    return (
        {
            "protocol": PLAN,
            "resource": usage,
            "preflight": q,
            "series": sha(encode(catalog)),
            "comparison": study,
            "isolated": programs,
            "model": roster["model"],
            "cpu_only": True,
            "g2": False,
            "adopt": False,
            "usd": 0,
        },
        catalog,
        paths,
    )
