"""Audit two prospective Q6 studies with sealed builds and disjoint inputs."""

import json
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_dense_archive as prior
from . import dream_slab366_memory as source_history
from . import dream_slab_archive as previous
from . import dream_vocab_cpu as cpu
from . import dream_vocab_plan as choices
from . import dream_vocab_verify as audit
from .dream_match import need

same = audit.same
load = prior.load
ROOT = Path(__file__).parent
MODULE = "lab.portable_gpu.dream_vocab_worker"
RANGES = {369: tuple(range(8)), 371: tuple(range(8, 16))}
BINS = {
    "checked": "1a90ad7b3dddba5370803be58ea7cb08c4fc3e6af5e72f9ef3371600c0abc642",
    "release": "ebdf2bed6a32d772f47af21929e226695580c1e797d9818a2fc1858b264f2f9a",
}
OPERATOR = {
    "checked": "0d7f97037452577dfb06dd69cc45e34d43a2a6297faa6d797eaea551e52e3b5e",
    "release": "b99f42975197613b8cacd8aab436b6ef406b874ad8962fae05e1fc02338c4b74",
}
HISTORICAL = tuple(
    [
        f"wave{v}-stock-{i}.z"
        for v, n in ((340, 2), (342, 2), (345, 6), (348, 4), (352, 2), (355, 6))
        for i in range(n)
    ]
    + [f"wave{v}-stock-{i}.z" for v in (361, 363) for i in previous.RANGES[v]]
)


def sequence(revision, timed):
    need(
        type(revision) is int and revision in RANGES and type(timed) is bool,
        "unknown stage",
    )
    for j in RANGES[revision]:
        for stage in ("stock", "parent", "checked", "exact"):
            yield stage, j, f"wave{revision}-{stage}-{j}"
    if timed:
        for j in RANGES[revision]:
            yield "timed", j, f"wave{revision}-timed-{j}"


def builds(raw):
    cost = 0
    for option in ("checked", "release"):
        name = f"build368-{option}"
        descriptor = load(raw, name)
        control = descriptor["control"]
        same(descriptor["sanitizer"], option == "checked")
        need(descriptor["source"] == sha(raw["source368.json"]), "different build")
        prior.trace.prior._process(
            control,
            name,
            ["-c", cpu.compiler(), option],
            raw[name + ".monitor"].decode(),
            b"",
        )
        receipt = {
            "unit": "ggml-cpu.c",
            "source": cpu.C,
            "binary": BINS[option],
            "objects": cpu.base.native.OBJ_HASH,
            "parent": {
                "unit": "repack.cpp",
                "source": cpu.base.PARENT,
                "binary": cpu.base.PARENT_DSO,
                "objects": cpu.base.native.OBJ_HASH,
            },
            "linked": prior.trace.OBJECT,
            "operator": OPERATOR[option],
        }
        same(descriptor["receipt"], receipt)
        need(
            sha((json.dumps(receipt) + "\n").encode()) == control["stdout"],
            "different compiler output",
        )
        cost += control["elapsed_ns"]
    return cost


def sources(raw):
    source = load(raw, "source368")
    proposal = choices.select(raw, source["topology"])
    same(proposal, load(raw, "programs368"))
    same(proposal["arms"], list(audit.PROGRAMS))
    same(proposal["signature"], audit.IDENTITY)
    staged = load(raw, "staged368")
    need(
        source["unit"] == cpu.C
        and source["projection"] == cpu.CPP
        and source["upstream"] == cpu.base.native.CPU
        and source["packet"]
        == sha(raw["packet.json"])
        == load(raw, "source360")["packet"]
        and source["parent"] == cpu.base.PARENT
        and source["program"] == sha(cpu.compiler().encode())
        and source["programs"] == sha(raw["programs368.json"])
        and source["sandbox"] == sha(raw["record368.py"])
        and source["staged"] == sha(raw["staged368.json"])
        and source["generator"] == sha(Path(cpu.__file__).read_bytes())
        and source["flow"] == sha(Path(cpu.ir.__file__).read_bytes())
        and source["planner"] == sha(Path(choices.__file__).read_bytes())
        and staged["lab/portable_gpu/dream_vocab_worker.py"]
        == sha((ROOT / "dream_vocab_worker.py").read_bytes()),
        "unknown image or parent",
    )
    binaries = {
        "stock": audit.check.STOCK,
        "parent": audit.check.RELEASE,
        "checked": BINS["checked"],
        "exact": BINS["release"],
        "timed": BINS["release"],
    }
    return sha(encode(staged)), binaries, builds(raw)


def used_inputs(raw):
    used = previous.used_inputs(raw)
    for k in HISTORICAL[-8:]:
        need(sha(raw[k]) == source_history.PINS[k], "foreign width")
        for group in audit.unpack(raw[k])["panels"]:
            used.update(t["prompt"] for t in group["inputs"])
    need(len(used) == 210, "unexpected history")
    need(
        sha(raw["prior107timed.json"]) == choices.PREVIOUS["prior107timed.json"],
        "alien vocabulary",
    )
    for row in load(raw, "prior107timed")["records"]:
        used.update(token["prompt"] for token in row["inputs"])
    need(len(used) == 307, "unexpected overlap")
    return used


def check_plan(raw, revision, design):
    plan = load(raw, f"plan{revision}")
    need(sha(raw[f"plan{revision}.json"]) == design, "unapproved plan")
    staged, binaries, cost = sources(raw)
    same(plan["binaries"], binaries)
    same(plan["sequence"], [v[2] for v in sequence(revision, True)])
    same(plan["cases"], [audit.sizes(i) for i in range(32)])
    same(plan["parts"], audit.SPLIT)
    same(plan["orders"], ["A_B_AA", "B_A_AA"])
    same(plan["rotation"], [audit.schedule("timed", i) for i in range(32)])
    same(plan["controls_by_case"], [audit.controls(i) for i in range(32)])
    need(
        plan["source"] == sha(raw["source368.json"])
        and plan["worker"] == sha((ROOT / "dream_vocab_worker.py").read_bytes())
        and plan["runner"] == sha(raw["launch368.py"])
        and plan["watcher"] == sha(raw["gate368.py"])
        and plan["spec"] == sha(raw["pre368.md"])
        and plan["part"] == revision
        and plan["controls"] == 2
        and plan["windows"] == 1104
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
    if revision == 371:
        receipt = load(raw, "frozen370")
        need(
            plan["earlier"] == sha(raw["frozen370.json"])
            and receipt["state"] == sha(raw["state370.json"])
            and receipt["prediction"] == sha(raw["prediction370.json"])
            and receipt["results"] == sha(raw["attest369.json"])
            and receipt["plan"] == sha(raw["plan369.json"])
            and load(raw, "qualified369")["stamp"] < receipt["stamp"] < plan["stamp"],
            "missing forward commitment",
        )
    else:
        need(plan["earlier"] is None, "shadow history")
    return plan, staged, binaries, cost


def evidence(raw, revision, design, timed, *, trained=None):
    need((revision == 371) == (trained is not None), "wrong split")
    plan, staged, binaries, cost = check_plan(raw, revision, design)
    used = used_inputs(raw)
    if trained is not None:
        need(set(trained) == set(range(16)), "incomplete training")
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
        stop = doc["panels"][-1]["live"]["run"][1]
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
            "build_ns": cost if revision == 369 else 0,
            "workers": len(sessions),
            "end_ns": last,
            "peak_rss_kib": max(item["rss_kib"] for item in sessions.values()),
        },
    )


def identities(raw):
    """Match performance history to the system and an exact arm ABI."""
    source = load(raw, "source368")
    platform = {
        "device": source["topology"],
        "engine": audit.check.identity("stock"),
        "compiler": source["compiler"],
        "parent": source["parent"],
    }
    design = {
        "source": source["unit"],
        "operator": source["projection"],
        "programs": audit.PROGRAMS,
        "arms": list(audit.IDENTITY),
        "model": source["staged"],
        "binaries": [
            load(raw, "build368-" + v)["receipt"]["binary"]
            for v in ("checked", "release")
        ],
        "study": sha(raw["pre368.md"]),
    }
    return sha(encode(platform)), sha(encode(design))
