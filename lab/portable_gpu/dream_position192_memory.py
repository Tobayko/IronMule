"""Link the timing contrast and the decision certificate without inventing causal labels."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_invariant191 as proof
from . import dream_matched190 as matched
from . import dream_pairs190 as pairs
from . import dream_position189 as positions
from . import dream_priority191 as replay
from . import dream_store188_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "780fd089eeed1b6c24cbc23aba21e9e473f188f113eef7025ab8c0eaa7a8c141"
EXTERNAL = prior.EXTERNAL
INPUTS = {k: prior.PINS[k] for k in ("result186.bin", "host186.json", "audit187.json")}
ROUTES = ("origin157.json", "routes158.json", "bounds158.json")
PINS = {
    "pre189.md": "8c1fc275e7fdf6d42fe1c4386f769c4191fcbb626093fa0a982cb150bde7f01c",
    "pre190b.md": "203868a1dd0a1a2df48f180f0ded0bba30b7ca67670190f219b962208df89e16",
    "pre191b.md": "51ea527a6ed5ab7662fbeccc7b3d1f674df9039154e1e5d180c01ef08ef4bacf",
    "lesson188.json": "2e1d459069e6298cada909b0169daefed6c7e0a3b0d1e6802fc50cb8bb923276",
    "reference.json": "508493c34ae724abeb8263e15476b1e753e124d7b4a09bb5747c97feb6f409f5",
    "device173.json": "0d2a9936e034ee05c9b05076e74a543ba9fc0094a5cd0ec1768270bc72229a1b",
    "positions.json": "36dfa9b078bcd1e15cd921dd28da18def7f43b6c7325843da90dc7fdef28d056",
    "transfer.json": "dee97702d6c7686c52a05c9e994ffe4b36fda0fbf9a1782a85f2565b10f90ec7",
    "origin157.json": "8b9558e2a76951ef1eb875ff4f967020b70f75464fa6ac246ea95e16d22e53d4",
    "routes158.json": "3069bce6a4dbf34711e5de1f24e0c9e84a301799406f6c71d0736a14ae94650c",
    "bounds158.json": "a9bae15a8dcee52a805ad7f2f563f18daa874c63963ab336296bf0a3313918b5",
    "profile189.json": "875c37b5aed648d09a1130074c2db02b52aa5cff7b3c62d5740c3f4c624eed8b",
    "contrasts190.json": "d6a2151ddec19878d0075ac2b9e1389218361fcc28baf7179df863d27912cc23",
    "labels190.json": "b54824996b9cb7582625db9bd9b3319f7439a5593dd22228a92dc22b387b9b25",
    "pairs190.json": "46f1e35af0fdd345e964d63fd7a98956a531168a65b0416c784b7a1078a80f98",
    "search191.json": "f5f0a2a08078e1c4abad04fd04306d9918fdbce9fd25c3afb0c68a02e41ee72e",
    "invariant191.json": "8864bc93c9d716b5fd7a8d6bd75824b445bcbc4d77cbdd61d436321937fe1e51",
}
OTHER = {
    "tests/engine/test_dream_position189.py": "192a2ce43474e50b52255fd397b85b5a721bf20d1dfa5fc00192fe385e2577d8"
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

    parent = parse("lesson188")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_independent_payload_identity_and_live_provenance_before_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == parse("host186")["actual"] == INPUTS["result186.bin"]
        and parent["counts"] == parse("audit187")["stats"],
        "stale observation",
    )
    need(
        all(PINS[k] == prior.INPUTS[k] for k in ("reference.json", "device173.json"))
        and all(PINS[k] == matched.origin.PINS[k] for k in ROUTES),
        "different clocks or labels",
    )
    rows = parse("profile189")
    positions.reconcile(rows, raw)
    contrast = matched.timing(rows)
    counts = matched.route_test(raw)
    routes = pairs.report(raw)
    search = replay.audit(rows)
    certificate = proof.assess(rows, search)
    for k, data in (
        ("contrasts190", contrast),
        ("labels190", counts),
        ("pairs190", routes),
        ("search191", search),
        ("invariant191", certificate),
    ):
        need(encode(data) == encode(parse(k)), "different analysis")
    return parent, contrast, counts, routes, search, certificate


def diagnose(reports):
    parent, contrast, counts, routes, search, certificate = reports
    timing = {k: contrast["blocks"][k]["matrix"] for k in ("pair55", "other")}
    need(
        all(
            v["above_every_phase"] == v["above_both"] == v["count"]
            for v in timing.values()
        )
        and all(
            sum(v["j16_comparison"]["first"]) * matched.UNIT
            < sum(v["j16_comparison"]["late_x72"])
            for v in counts["runs"]
        )
        and all(v["direction"] == "undetermined" for v in routes["runs"])
        and not search["strict_advantage"]
        and certificate["prefix"] == search["training_constant"]
        and certificate["online_forecasts_avoided"] == certificate["lookups"] == 584,
        "changed diagnosis",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["search191.json"],
        "level": "archived_a6000_blocked_contrast_separate_j16_bounds_and_offline_policy_proof",
        "hypothesis": "a_shared_startup_multiplier_accounts_for_both_expert_delays",
        "observation": "expert_excess_persists_against_both_adjacent_controls_in_each_phase",
        "assumption": "phase_matched_work_is_comparable",
        "groups": timing,
        "route_runs": len(counts["runs"]),
        "ambiguous_concentration_runs": len(routes["runs"]),
        "joined_archives": False,
        "adaptive_advantage": False,
        "invariant_order": certificate["prefix"],
        "diagnostic_model": certificate["model"],
        "diagnostic_observations": certificate["lookups"],
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "repeat_weight_updates_with_proven_invariant_prefix"],
        "unresolved": [
            "device_execution",
            "attention_row_identity",
            "actual_scatter_writes",
            "same_run_counts_and_clocks",
            "service_gain",
        ],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_same_run_tile_counts_and_independent_execution_proof_before_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "store188_memory",
        "position189",
        "matched190",
        "pairs190",
        "priority191",
        "invariant191",
        "position192_memory",
        "dual181",
        "dual182",
        "dual183",
        "clock160_memory",
        "tilings158",
        "fixup149",
        "fixup151",
        "cost119",
        "reuse173",
        "coverage134",
        "edges155",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "store188_lesson")
        proof = p.plan.record(db, "store188_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        old = p.plan.record(db, "clock160_evidence")
        need(
            old
            and old["payload"]["pins"] == matched.origin.PINS
            and all(db.read_artifact(old["id"], k) == raw[k] for k in ROUTES)
            and all(
                db.read_artifact(proof["id"], k) == raw[k]
                for k in ("reference.json", "device173.json")
            ),
            "missing independent archive",
        )
        tip = parent
        for key in ("position192_evidence", "position192_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"], old["id"]]
        evidence = p.plan.save(
            db,
            "position192_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "position192_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["search191.json"] and encode(identity) == encode(INPUTS),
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
