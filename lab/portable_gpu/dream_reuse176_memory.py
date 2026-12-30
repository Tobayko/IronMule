"""Retain the limits of co-residence inference, never certify device reuse."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_reuse174 as study
from . import dream_share175 as share
from . import dream_stream172_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "d48f96f7c737774d7c97f640ba713165499fc2fe39a5256eecd01b70f1328bd3"
EXTERNAL = prior.EXTERNAL
INPUTS = {k: prior.PINS[k] for k in ("study171.json", "scope171.json", "binding.json")}
PINS = {
    "pre173.md": "405b1cbe827f521ae8a28da985652232b5cf25ad7576f3308b3bea9df7d70e4e",
    "lesson172.json": "559e61bfd62d93692802d853e028aa04b963ca6fdeecae64c93e672dcd1b8f5d",
    "routed.json": "69d20051ac17a1ee94fe6cd8e6bdedc32ac1baef3e984e527229e0653348a15c",
    "reference.json": "508493c34ae724abeb8263e15476b1e753e124d7b4a09bb5747c97feb6f409f5",
    "decode138.json": "623d1ab3666fb3e254805cc3f01722d4d019caae2efb7c1b2eea77fb3127549f",
    "origin173.json": "8dce822ca36e68e2e65ae5b912a22b71cb33c3e0c18e9cf99635620b12fdd7e0",
    "device173.json": "0d2a9936e034ee05c9b05076e74a543ba9fc0094a5cd0ec1768270bc72229a1b",
    "bounds174.json": "bbd4dfe0a085d1245e1694b121d5e1b293e3bf82040c3ca7023de4c738908c4e",
    "simulation175.json": "8c4c126937627f8cfe7249ad339ab1065edfce4d60a626258e31a7aa16df4a52",
}
OTHER = {
    "tests/engine/test_dream_reuse173.py": "28cc594f10bbd61e209ac702273b660514332745126aa2745cecb6979553f9c4"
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

    parent = parse("lesson172")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "audit_actual_gpu_expert_routing_and_reuse_before_any_transfer",
        "foreign task",
    )
    dev = parse("device173")
    need(
        dev["archive"] == study.device.cov.PROFILE
        and len(dev["markers"]) == 12
        and not any(
            dev[k]
            for k in (
                "routing_observed",
                "cache_observed",
                "host_rows_observed",
                "helpers_interchangeable_proven",
            )
        )
        and dev["http_bound"] is None,
        "device attribution",
    )
    for marker in dev["markers"]:
        need(sum(marker["partition_ns"].values()) == marker["span_ns"], "lost time")
    need(
        sum(m["span_ns"] for m in dev["markers"]) == dev["span_ns"]
        and {
            k: sum(m["partition_ns"][k] for m in dev["markers"])
            for k in dev["partition_ns"]
        }
        == dev["partition_ns"],
        "incorrect totals",
    )
    bounds = study.audit(raw["routed.json"])
    need(encode(bounds) == encode(parse("bounds174")), "changed ranges")
    simulation = parse("simulation175")
    history = simulation["history"]
    need(
        simulation["kind"] == "simulation"
        and not any(simulation[k] for k in ("performance", "serving", "device"))
        and simulation["controls"] == 7
        and len(set(simulation["pins"])) == 6
        and tuple(x["role"] for x in history) == share.bias.SCHEDULE
        and history[1] == history[3]
        and simulation["conditional_split"] == history[1]["projection"],
        "incomplete simulated passes",
    )
    for item in history:
        need(
            len(item["pairs"]) == (2 if item["role"] == "B" else 0),
            "control contamination",
        )
        for pair in item["pairs"]:
            need(
                pair["repeats"] == 13
                and len({s["table"] for s in pair["slots"]}) == 1
                and len({s["routing"] for s in pair["slots"]}) == 3,
                "changed fixture",
            )
            for s, observed in zip(pair["slots"], bounds["synthetic"][:3], strict=True):
                need(
                    all(
                        s[k] == observed[k]
                        for k in (
                            "active",
                            "busy",
                            "shared",
                            "mixed",
                            "mixed_positions",
                            "mixed_q4_ctas",
                            "repeated_logical_q4_blocks",
                        )
                    ),
                    "slot mismatch",
                )
    return parent, dev, bounds, simulation


def diagnose(reports):
    parent, dev, bounds, sim = reports
    span = dev["span_ns"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation175.json"],
        "level": "archived_device_timing_and_counterexamples_with_simulated_routes",
        "hypothesis": "expert_histogram_and_shared_expert_count_identify_joint_j8_work",
        "observation": "refuted_by_distinct_stable_assignments_with_the_same_table",
        "partition_ns": dev["partition_ns"],
        "span_ns": span,
        "matrix_fraction": [
            sum(dev["partition_ns"][k + "_matrix"] for k in ("q4", "q5")),
            span,
        ],
        "helper_bound": dev["optimistic_q5_helper_deletion_speed_ratio"],
        "per_call_conditional_range": bounds["per_call_110_marginal"],
        "counterexamples": [[c["shared"], c["mixed"]] for c in bounds["synthetic"]],
        "conditional_split": sim["conditional_split"],
        "metric_deltas": None,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_shared_tiles_from_histogram_or_launch_grid"],
        "unresolved": [
            "device_token_order",
            "actual_q4_routes",
            "independent_q5_routes",
            "cache_hits",
            "http_effect",
        ],
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "verify_backend_row_permutation_before_request_level_device_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "stream172_memory",
        "reuse173",
        "reuse174",
        "share175",
        "sim175",
        "reuse176_memory",
        "shape121",
        "bind126",
        "trace126",
        "bias131",
        "coverage134",
        "decode139",
        "slots141",
        "capture143",
        "edges155",
        "sim139",
        "sim155",
        "carry109_gpu",
        "route130",
        "coupled_gpu",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "stream172_lesson")
        proof = p.plan.record(db, "stream172_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("reuse176_evidence", "reuse176_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "reuse176_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "reuse176_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation175.json"] and encode(identity) == encode(INPUTS),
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
