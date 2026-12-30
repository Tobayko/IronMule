"""One-way evidence from two rejected integrations to phase-specific costs."""

from ironmule._experience_store import encode, sha

from . import dream_pack106_memory as prior
from . import dream_pair_scope as scope
from . import dream_wave106_check as check
from . import dream_wave106_worker as worker
from .dream_match import need

p = prior.p
PINS = {
    "waveplan.json": "a9dc296b63e0c441e0a89ae5a05ee7c3aed1adf35455ce48ee40f9c5e4f6d351",
    "scope.json": "0fbcea6f835103a311cbd34864ff378789969ce34481178a708d84be04806e6c",
    "wide.md": "be23750c18b00e65e61a6a156ce0a6bfec9c323827fd1d70aa2f6060f4d80493",
    "wide106.json": "07389fa5d254e061460624a7cceed7bb204d60d1cc63965b98eda6a10556aa09",
    "fresh106.json": "34f69cfb33b85fe17293309a4f901ca5c479018af857a12ef72125250117b999",
    "wide_trace.json": "78f7e11a2d0f87d4ad3c0abd904302667a9b747f3feb0e8066f42233b6ad1e58",
    "wide_stock.json": "85457b677897cb49c4ddb9dc03a62dc5a651337cc16f666e3da35776e25467b3",
}
PARENT = "820bdd483f0d41f03501e372850688e34718398c769e563fef82c5e943e3f433"


def read(folder):
    return {
        k: prior.parent.study.parent.study.pinned(folder / k, digest)
        for k, digest in PINS.items()
    }


def reconcile(folder, files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound profile")
    d = prior.reconcile(prior.read(folder))
    doc = {
        k[:-5]: prior.parent.parse(v) for k, v in files.items() if k.endswith(".json")
    }
    need(
        encode(scope.diagnose(d)) == encode(doc["scope"])
        and doc["scope"]["parent_lesson"] == PARENT
        and doc["scope"]["include_first_group_and_decode"],
        "scope changed",
    )
    need(
        encode(prior.diagnose(d)) + b"\n" == (folder / "lesson106.json").read_bytes(),
        "changed parent",
    )
    plan = doc["waveplan"]
    need(
        plan["source"] == PARENT and plan["observe"] == doc["scope"]["observe"],
        "stale probe",
    )
    for k, v in plan["scope"].items():
        need(
            sha((p.ROOT.parent.parent / k).read_bytes()) == v, "changed profiling code"
        )
    for k, v in plan["files"].items():
        need(PINS[k] == v, "changed profile inputs")
    previous = doc["fresh106"]["earlier"]
    need(
        [sha(encode(row)) for row in previous]
        == [x["inputs"] for x in d["stock"]["records"]],
        "unlinked earlier prompts",
    )
    earlier = {
        x["prompt"]
        for row in d["profile"]["records"] + d["pairs"]["records"]
        for x in row["inputs"]
    }
    earlier.update(x["prompt"] for row in previous + d["census"] for x in row)
    fresh = doc["fresh106"]["cases"]
    prompts = {x["prompt"] for row in fresh for x in row}
    need(len(prompts) == 48 and not prompts.intersection(earlier), "reused prompts")
    result = check.diagnose(
        doc["wide_trace"],
        doc["wide_stock"],
        fresh,
        d["fixture"]["identity"],
        doc["wide106"]["binary"],
        worker.base.build.LIBS["ggml-cpu"],
    )
    return plan, result


def lesson(result):
    stages = {}
    for name in ("early", "target", "other", "decode"):
        profiles = [panel["families"][name] for panel in result["panels"]]
        leaders = [max(panel, key=panel.get) for panel in profiles]
        first = leaders[0]
        if all(
            x == first and list(c.values()).count(c[first]) == 1
            for c, x in zip(profiles, leaders, strict=True)
        ):
            stages[name] = first
    return {
        "prior": PARENT,
        "profile": PINS["wide_trace.json"],
        "evidence": "descriptive_cpu_excerpt",
        "scope": "two_workers_four_blocks",
        "consistent_phase_leaders": stages,
        "forecast": None,
        "measured_gain": None,
        "cause_confirmed": False,
        "gpu_effect": None,
        "next": result["next"],
        "probe": result["isolated_probe"],
        "advisory_only": True,
        "recheck_full_depth_share": True,
        "stop_same_panel": True,
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    blobs = read(folder)
    plan, result = reconcile(folder, blobs)
    summary = lesson(result)
    code = p.scope("wave106_memory", "wave106_check", "pair_scope", "wave106_worker")
    with p.locked(store) as db:
        parent = p.plan.record(db, "pack106_lesson")
        claim = p.plan.record(db, "wave106_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and encode(claim["payload"]) == encode(plan)
            and claim["scope"] == plan["scope"],
            "missing registration",
        )
        tip = claim
        for key in ("wave106_evidence", "wave106_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale profile")
        deps = [claim["id"], parent["id"]]
        evidence = p.plan.save(
            db,
            "wave106_evidence",
            code,
            {"pins": PINS, "assessment": sha(encode(result)), **p.plan.DENY},
            deps,
            blobs,
        )
        p.plan.save(db, "wave106_lesson", code, summary, [evidence, *deps])
    return summary


def next_probe(store, folder, identity, source):
    need(
        source == PINS["wide_trace.json"]
        and encode(identity)
        == encode(prior.parent.parse(read(folder)["wide_trace.json"])["identity"]),
        "foreign profile",
    )
    summary = remember(store, folder)
    return {
        "observe": summary["next"],
        "family": summary["probe"],
        "require_fresh_inputs": True,
        "max_proposals": int(bool(summary["probe"])),
        "avoid": source,
        "stop_repetition": True,
        **p.plan.DENY,
    }
