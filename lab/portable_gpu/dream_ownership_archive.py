"""Independent receipts for two disjoint acquisition screens on one CPU.

An operator pins each complete plan before launching the first worker.
No claim can be made from an unverified log or an estimated cost.
"""

from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_colpair386_memory as previous
from . import dream_colpair_archive as earlier
from . import dream_dense_archive as prior
from . import dream_ownership_cpu as cpu
from . import dream_ownership_verify as audit
from .dream_match import need

same = audit.same
load = prior.load
ROOT = Path(__file__).parent
MODULE = "lab.portable_gpu.dream_ownership_worker"
UNIT = "ad52c8ddefbbad78f7da5f8808c3298f20a2380a97f8cc096e713afd995ebeed"
RANGES = {388: tuple(range(4)), 390: tuple(range(4, 8))}
BINS = (
    "8712f1769aad0eccd2e7e84eae1ee20a77689a861401bbae81623d63a51dddbb",
    "0d26d8434d4191529d0219ac1d26d79e0c7583fe9af8fce76a41da1401d97c8e",
)


def sequence(revision, timed):
    need(
        type(revision) is int and revision in RANGES and type(timed) is bool,
        "invalid phase",
    )
    for i in RANGES[revision]:
        for stage in ("stock", "checked", "parent", "exact"):
            yield stage, i, f"wave{revision}-{stage}-{i}"
    if timed:
        for i in RANGES[revision]:
            yield "timed", i, f"wave{revision}-timed-{i}"


def sources(raw):
    source = load(raw, "source387")
    for k in (
        "attest367.json",
        "attest375.json",
        "attest381.json",
        "attest385.json",
        "packet.json",
    ):
        need(sha(raw[k]) == (previous.PINS | previous.INPUTS)[k], "unknown predecessor")
    proposal = cpu.ir.propose(
        load(raw, "attest375"),
        load(raw, "attest367"),
        source["topology"],
        load(raw, "attest385"),
        load(raw, "attest381"),
    )
    same(proposal["signatures"], audit.TAGS)
    same(
        proposal["first_tile"],
        [[row[0] if row else 0 for row in audit.covers(a)] for a in range(1, 9)],
    )
    need(
        proposal["action"] == "screen" and not proposal["adopt"],
        "unsupported computation",
    )
    same(proposal, load(raw, "programs387"))
    same(proposal["programs"], list(audit.PROGRAMS))
    same(proposal["shapes"], audit.SHAPES)
    staged = load(raw, "staged387")
    need(
        source["unit"] == UNIT
        and source["upstream"] == cpu.base.old.PIN
        and source["packet"] == sha(raw["packet.json"])
        and source["parent"] == cpu.base.base.PARENT
        and source["program"] == sha(cpu.base.compiler().encode())
        and source["programs"] == sha(raw["programs387.json"])
        and source["sandbox"] == sha(raw["record387.py"])
        and source["staged"] == sha(raw["staged387.json"])
        and source["generator"] == sha(Path(cpu.__file__).read_bytes())
        and source["flow"] == sha(Path(cpu.ir.__file__).read_bytes()),
        "unknown image or parent",
    )
    need(
        staged["lab/portable_gpu/dream_ownership_worker.py"]
        == sha((ROOT / "dream_ownership_worker.py").read_bytes()),
        "wrong worker",
    )
    binaries = {
        "stock": audit.check.STOCK,
        "checked": load(raw, "build387-checked")["receipt"]["binary"],
        "parent": audit.check.RELEASE,
        "exact": load(raw, "build387-release")["receipt"]["binary"],
        "timed": load(raw, "build387-release")["receipt"]["binary"],
    }
    need(len(set(binaries.values())) == 4, "aliased builds")
    same([binaries["checked"], binaries["exact"]], BINS)
    for name in ("dream_slab_worker", "dream_dense_worker", "dream_colpair_worker"):
        same(
            staged[f"lab/portable_gpu/{name}.py"],
            sha((ROOT / (name + ".py")).read_bytes()),
        )
    cost = prior.builds(raw, 387, source, binaries)
    return sha(encode(staged)), binaries, cost


HISTORICAL = (
    *earlier.HISTORICAL,
    *(f"wave{v}-stock-{i}.z" for v in (378, 380) for i in earlier.RANGES[v]),
)


def used_inputs(raw):
    used = earlier.used_inputs(raw)
    need(len(used) == 549, "changed prompt count")
    for key in HISTORICAL[-8:]:
        need(sha(raw[key]) == previous.PINS[key], "changed prompt record")
        for group in audit.unpack(raw[key])["panels"]:
            for token in group["inputs"]:
                need(token["prompt"] not in used, "unexpected replay")
                used.add(token["prompt"])
    need(len(used) == 569, "incomplete prompt history")
    return used


def check_plan(raw, revision, design):
    plan = load(raw, f"plan{revision}")
    need(sha(raw[f"plan{revision}.json"]) == design, "unapproved plan")
    staged, binaries, cost = sources(raw)
    same(plan["binaries"], binaries)
    same(plan["sequence"], [v[2] for v in sequence(revision, True)])
    same(plan["widths"], audit.WIDTHS)
    same(plan["parts"], audit.SPLIT)
    same(plan["edges"], audit.EDGES)
    same(plan["orders"], ["A_B_AA", "B_A_AA"])
    same(
        plan["rotation"],
        [
            [
                audit.schedule("timed", i, k, j)
                for k, (_, _, count) in enumerate(audit.SHAPES)
                for j in range(count)
            ]
            for i in range(16)
        ],
    )
    need(
        plan["source"] == sha(raw["source387.json"])
        and plan["worker"] == sha((ROOT / "dream_ownership_worker.py").read_bytes())
        and plan["runner"] == sha(raw["launch387.py"])
        and plan["watcher"] == sha(raw["gate387.py"])
        and plan["spec"] == sha(raw["pre387.md"])
        and plan["part"] == revision
        and plan["controls"] == 2
        and plan["windows"] == 2688
        and not plan["adopt"]
        and not plan["g2"]
        and plan["repeat"] == plan["usd"] == 0,
        "changed limits",
    )
    need(
        all(
            sha((ROOT.parents[1] / k).read_bytes()) == v
            for k, v in plan["frozen"].items()
        ),
        "changed code",
    )
    need(all(sha(raw[k]) == v for k, v in plan["rules"].items()), "changed scoring")
    if revision == 390:
        receipt = load(raw, "frozen389")
        need(
            plan["earlier"] == sha(raw["frozen389.json"])
            and receipt["state"] == sha(raw["state389.json"])
            and receipt["prediction"] == sha(raw["prediction389.json"])
            and receipt["results"] == sha(raw["attest388.json"])
            and receipt["plan"] == sha(raw["plan388.json"])
            and load(raw, "qualified388")["stamp"] < receipt["stamp"] < plan["stamp"],
            "missing forward commitment",
        )
    else:
        need(plan["earlier"] is None, "shadow history")
    return plan, staged, binaries, cost


def evidence(raw, revision, design, timed, *, trained=None):
    need((revision == 390) == (trained is not None), "wrong split")
    plan, staged, binaries, cost = check_plan(raw, revision, design)
    used = used_inputs(raw)
    if trained is not None:
        need(set(trained) == set(range(8)), "incomplete training")
        used.update(
            token["prompt"] for cell in trained.values() for token in cell["inputs"]
        )
    metadata = audit.unpack(raw[f"monitor{revision}.z"])
    same(sorted(metadata), sorted(v[2] for v in sequence(revision, timed)))
    sessions, original = {}, {}
    seen = set()
    last, last_utc, elapsed = plan["stamp"], 0, 0
    preflight = 0
    clearance = None
    for stage, index, name in sequence(revision, timed):
        record = metadata[name]
        start, end = record["start"], record["end"]
        doc = audit.unpack(raw[name + ".z"])
        ctrl = prior.verify_process(
            record,
            doc,
            stage=stage,
            index=index,
            name=name,
            binary=binaries[stage],
            staged=staged,
            module=MODULE,
            worker=plan["worker"],
            protocol=design,
        )
        need(ctrl["monitor"] not in seen, "reused receipt")
        seen.add(ctrl["monitor"])
        first = doc["panels"][0]["live"]["run"][0]
        if doc["synthetic"]:
            first = doc["synthetic"][0][0]["records"][0][0]
        tail = doc["panels"][-1]
        stop = (
            tail["probes"][-1][-1]["records"][-1][1]
            if tail["probes"]
            else tail["live"]["run"][1]
        )
        stamp = datetime.fromisoformat(start["utc"])
        need(
            audit.check.number(start["start"])
            and audit.check.number(end["end"])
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
                and audit.check.number(clearance["stamp"])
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
    checked, ref, held = audit.qualify(sessions, binaries, used, RANGES[revision])
    qualification = {
        "protocol": design,
        "witnesses": sha(encode(original)),
        "checked": checked,
    }
    values = {}
    if timed:
        same(clearance, qualification | {"stamp": clearance["stamp"]})
        values = audit.evaluate(sessions, binaries, ref, held, RANGES[revision])
    return (
        qualification,
        ref,
        values,
        {
            "process_wall_ns": elapsed,
            "preflight_ns": preflight,
            "build_ns": cost if revision == 388 else 0,
            "workers": len(sessions),
            "end_ns": last,
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )


def identities(raw):
    """Match performance history to the system and an exact arm ABI."""
    source = load(raw, "source387")
    platform = {
        "device": source["topology"],
        "engine": audit.check.identity("stock"),
        "compiler": source["compiler"],
        "parent": source["parent"],
    }
    design = {
        "source": source["unit"],
        "programs": audit.PROGRAMS,
        "arms": list(audit.TAGS),
        "model": source["staged"],
        "binaries": [
            load(raw, "build387-" + v)["receipt"]["binary"]
            for v in ("checked", "release")
        ],
        "study": sha(raw["pre387.md"]),
    }
    return sha(encode(platform)), sha(encode(design))
