"""Bind the routes, endpoints and constructed controls. No timing labels."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_cross200_memory as prior
from . import dream_marginal203 as marginal
from . import dream_repair203 as repair
from . import dream_support201 as receipt
from . import dream_support202 as observed
from . import dream_support203 as search
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "4a0c8ab09b9e9de170911032ba3df5d58f04981be9cffac6afb38179fa10cb96"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in ("design197.json", "schedule199.json", "reference.json", "device173.json")
}
PINS = {
    "pre201.md": "6dd10865998b120d0b70c771ef5ac30c346badeb03e2fc03269c21e11134d3b7",
    "pre203b.md": "00118362f5dd268548a95f7f1b2eb89266584d674163a94eb5ca6d876f797a07",
    "pre203c.md": "3f37875ce6968889a150f361991f4382a40f9afc711f6e307aaa0e3d4ed198c8",
    "lesson200.json": "ea832f32c8da6c9e9275e5cf0fb20e402cfddb37c7e8f6ca684ce83a2c890005",
    "ranks201.bin": "59271a4eb41154970c2a573bf754626b8c6ab0d7c9874829cb71f5a24020e573",
    "source201.json": "7288af201dd9cde3803999c8c059d3fbe295261f7a05af3034f5c359669e2e03",
    "clock201.json": "b664ba40e644ace6f22da7215cde845bd78bd21226b3b48f41b78ec47c4578e7",
    "observed202.json": "1dea28d181b18ce03033e655c7ddbc834f24b4fa0ff09f957110c0aaec9b05e5",
    "scan203.json": "63b96ebf20b61280164ff242326a1750d4f5de5807f1dfe0f3fc51e3f5238b36",
    "marginal203.json": "a841ef905b52be03a590a2bd6890f30867c69709926c32b66ce47af2d50d20ad",
    "repair203.json": "fac26650edd50ff41a134ea122d3288f5c0de7a2ed4f44a81e6408517828b86b",
    "cpu-stock.json": "7f5e7be4487baa48d9a3000858f0c9ee84b354590e5a4bf3af82eb263e09b3b6",
    "cpu-split.json": "81c760de74cb352f51a6082da231f7330ee4a957a962b4fe163a1ed46fc908ff",
    "cpu-reference.json": "796130257fd7701bfb9094dbf61b563719320b9894b56f35e65aa5e55c321f7a",
    "cpu-routed.json": "69d20051ac17a1ee94fe6cd8e6bdedc32ac1baef3e984e527229e0653348a15c",
}
OTHER = {
    "tests/engine/test_dream_support201.py": "2ab4043cbd31d6025719f391e9734ad0129d1da67191e6937e8a5cf36bfe6d09"
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def verify_origin(raw, files):
    data, proof = receipt.extract(files)
    need(
        data == raw["ranks201.bin"] and encode(proof) + b"\n" == raw["source201.json"],
        "different CPU selections or outcomes",
    )


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson200")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_independent_live_provenance_and_route_support_before_time_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["schedule199.json"],
        "stale diagnosis",
    )
    data = raw["ranks201.bin"]
    proof = parse("source201")
    clock = receipt.clock(raw)
    actual = observed.analyze(data, proof, parse("design197"))
    scan = search.report(data, proof)
    baseline = marginal.study(data, proof)
    revised = repair.study(data, proof, baseline)
    for name, value in (
        ("clock201", clock),
        ("observed202", actual),
        ("scan203", scan),
        ("marginal203", baseline),
        ("repair203", revised),
    ):
        need(encode(value) == encode(parse(name)), "changed " + name)
    return parent, actual, scan, revised


def diagnose(reports):
    parent, actual, scan, revised = reports
    need(
        all(
            not v["support"]["hits"]
            and v["directions"] == v["valid"] == v["unchanged_scatter_wrong"] == 24
            for v in actual.values()
        )
        and all(
            row["maps"] == 12 and not row["summary"]["either_boundary_joint_ways"]
            for group in scan.values()
            for row in group
        )
        and all(
            revised[k]["summary"]["lower"] == revised[k]["summary"]["matched"] == n
            and not revised[k]["summary"]["timing_eligible"]
            for k, n in (("equal", 12), ("mixed", 8), ("copy", 12))
        ),
        "unexpected coverage",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["repair203.json"],
        "level": "archived_cpu_excerpt_and_synthetic_rank_controls",
        "hypothesis": "crossed_controls_are_supported_by_recorded_selections",
        "observation": "no_disjoint_two_edit_quartet_at_observed_maps_in_bounded_neighborhood",
        "support110": actual["equal"]["support"],
        "swapped_mismatches110": actual["equal"]["stale_mismatches"],
        "synthetic": {k: v["summary"] for k, v in revised.items()},
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_prompt_or_output_identity_from_matched_loads"],
        "unresolved": parent["unresolved"]
        + ["rank_identity", "client_partition", "prompt_realizability"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_same_call_live_ranks_clocks_and_output_validation_before_time_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "support204_memory",
        "support201",
        "support202",
        "support203",
        "marginal203",
        "repair203",
        "cross200_memory",
        "cross197",
        "router_memory",
        "router_review",
        "shape121",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "cross200_lesson")
        proof = p.plan.record(db, "cross200_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        router = p.plan.record(db, "router_evidence")
        earlier = p.plan.record(db, "expert110_evidence")
        need(
            router
            and earlier
            and all(
                db.read_artifact(earlier["id"], k) == raw["cpu-" + k]
                for k in receipt.earlier.CPU
            ),
            "missing measurements",
        )
        verify_origin(
            raw, {k: db.read_artifact(router["id"], k) for k in receipt.archived.PINS}
        )
        tip = parent
        for key in ("support204_evidence", "support204_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"], router["id"], earlier["id"]]
        evidence = p.plan.save(
            db,
            "support204_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "support204_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["repair203.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
