"""Preserve a failed generalization and the boundary of the observer replay."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_case194 as cases
from . import dream_dual184_memory as observer
from . import dream_graph195 as graph
from . import dream_position192_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "bf32bd27242fa486071b3599eff070424631fce07ae03f7f381084a104ad3da2"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k]
    for k in (
        "profile189.json",
        "contrasts190.json",
        "reference.json",
        "device173.json",
        "invariant191.json",
        "search191.json",
    )
}
WITNESS = ("cuda181.json", "host182.json")
PINS = {
    "pre193.md": "66b6df4bed5ef267ade5824380e0fd74a27868e19045ed7dd4cf7c8549378aec",
    "structure195.md": "7b1f0190de6d0a7dd6e50205419d45c978adec35006ab3c49d8f3b2d24fd7db8",
    "lesson192.json": "476e2a03854c44c2d8f700c5fda2c9da059d9326641ce5403466c084d50c9ba5",
    "source195.json": "038eb6989e69a9c282d48a4e48b6f69aade750478287f6ad0e4f081437b2c8b2",
    "panels122.z": "a608fbdd94e632a14e71758dbc69d4e1bbe6faf8ea3eb62935b94016aad95346",
    "graph195.json": "e4d1937b4e7ffdfc44725138ed8cbe7bb031c6682c6f5cc2b2ef8122e8c24acf",
    "simulation194.json": "b780fda3d909187625bfacecf24f975a2138537f784df65f306da4a4281f0c39",
    "faults194.json": "93eca9324ee59d4e54809211c117517f09cac190c292fc7e863b01cf957c4ae3",
    "cuda181.json": "1f742588f35ddc34597e85464967f764510e9a483605134c9f4004133911358f",
    "host182.json": "69334a44030fd08a70f69c8495e0b03ba435aec19034442d28077d9f9ee5cdfd",
}
OTHER = {
    "tests/engine/test_dream_cohort193.py": "f911d210414f5391e72c32248c3d463c9cb02321f368a75f0c11c47134f943a3"
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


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

    parent = parse("lesson192")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_same_run_tile_counts_and_independent_execution_proof_before_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["search191.json"]
        and parse("search191")["training_constant"]
        == parent["invariant_order"]
        == parse("invariant191")["prefix"],
        "stale observation",
    )
    need(
        all(PINS[k] == observer.PINS[k] for k in WITNESS)
        and PINS["panels122.z"] == graph.origin.INPUTS["panels122.z"],
        "different witnesses",
    )
    timing = prior.matched.timing(parse("profile189"))
    need(
        encode(timing) == encode(parse("contrasts190"))
        and timing["blocks"]["pair55"]["matrix"] == parent["groups"]["pair55"],
        "changed service contrast",
    )
    report = graph.review(raw["panels122.z"], parse("source195"))
    need(encode(report) == encode(parse("graph195")), "changed graph timings")
    for result, shape in zip(parse("simulation194"), cases.SHAPES, strict=True):
        need(
            result["simulation"]
            and not any(
                result[k]
                for k in ("serving", "device_execution", "event_loss_excluded")
            )
            and result["schedule"] == list(cases.reader.steps)
            and result["marker"] == list(shape)
            and result["stages_checked"] == 2808
            and result["observations"] == 78
            and result["observer_ns"] == [0, 354000, 0, 342000, 0, 0],
            "unsupported simulation",
        )
    faults = parse("faults194")
    need(
        faults["simulation"]
        and len(faults["refused"]) == 3
        and not any(
            faults[k]
            for k in ("execution_proof", "authorized", "replaced_origin_detectable")
        ),
        "untrusted proof accepted",
    )
    return parent, report


def diagnose(reports):
    parent, report = reports
    pairs = report["comparisons"]
    total = report["stock"]["all"]
    need(
        not report["serving"]
        and not report["causal"]
        and total["all"]["both"] == 0
        and total["all"]["cells"] == 101
        and pairs["pairs"] == pairs["separated"] == 1638
        and all(
            pairs[k + "_strict"] == pairs["pairs"]
            for k in ("position", "active", "reuse")
        )
        and not any(
            pairs.get(k, 0) for k in ("opposed", "equal_active", "not_position")
        ),
        "different diagnostic",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["graph195.json"],
        "level": "archived_a6000_isolated_graph_clocks_and_simulated_join",
        "hypothesis": "a_30_percent_early_excess_also_recurs_in_every_warmed_constant_route_cell",
        "observation": "no_cell_replicates_both_controls_and_the_three_fixture_predictors_are_confounded",
        "assumption": "ordinal_phase_is_defined_within_each_fixed_series",
        "groups": total,
        "comparisons": pairs,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_live_cost_from_replayed_fixture_position"],
        "unresolved": parent["unresolved"]
        + ["fixture_order", "observer_bias", "independent_receipt_origin"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_independent_origin_and_discordant_routing_contrasts_before_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "cohort196_memory",
        "cohort193",
        "framing194",
        "case194",
        "graph195",
        "domain124_memory",
        "estimate122",
        "panel122",
        "sim183",
        "dual184_memory",
        "position192_memory",
        "position189",
        "matched190",
        "dual181",
        "dual182",
        "dual183",
        "coverage134",
        "bias131",
        "edges155",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "position192_lesson")
        proof = p.plan.record(db, "position192_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        old = p.plan.record(db, "domain124_evidence")
        dual = p.plan.record(db, "dual184_evidence")
        need(
            old
            and old["payload"]["inputs"] == graph.origin.INPUTS
            and dual
            and dual["payload"]["pins"] == observer.PINS
            and all(db.read_artifact(dual["id"], k) == raw[k] for k in WITNESS),
            "missing independent archive",
        )
        tip = parent
        for key in ("cohort196_evidence", "cohort196_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"], old["id"], dual["id"]]
        evidence = p.plan.save(
            db,
            "cohort196_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "cohort196_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["graph195.json"] and encode(identity) == encode(INPUTS),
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
