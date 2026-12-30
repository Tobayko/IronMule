"""Remember a cache rollback intervention separately from historical device timing."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_history146 as history
from . import dream_restore146 as restore
from . import dream_slots144_memory as prior
from . import dream_state147 as costs
from .dream_match import need

p = prior.p
source = prior.source
host = prior.host
PARENT = "86eb04e4fd92564fb05dd80c3f155bd29754413dee75c78a739a9c4a25b7e6de"
EXTERNAL = prior.EXTERNAL
INPUTS = prior.INPUTS | {
    name: prior.PINS[name]
    for name in ("scheduler142.json", "comparison142.json", "splits142.bin")
}
PINS = {
    "pre145.md": "9beb23bcad3a5e6297f0e77cfeedc79c38f2cd8592b34cb2fe901a2c676ba850",
    "pre146.md": "60ff4cdb2040f725299fa610a05c2a1c33c22156fcdb5814411b9b3705e8427d",
    "pre147.md": "ee56ead0d7b3fa79fbf149058a60f35c9e70be64b2be5529022c3a8846b9950d",
    "backlog145.md": "5beeb2173ec1cda456c72baff455c1505d0b74b8e777ea711c503ff5117936b8",
    "lesson144.json": "482afc5fa49cbae7dce0fab045246d50ae66eaa8bc17216415a7cfc657916070",
    "native145.py": "a1520cc42a28ae98680452cac9c9a6ba07f0496e3a56776c84fe5c91af2afc5e",
    "native146.py": "245c32f4fffdf0b1a234d56114249f2f89b878679226e47391bbbf254d3f590e",
    "native145.json": "6ddaf0297b3588a55d5ccb8a4ba3f8ef95fe29ca29565c6048cc65a426666d21",
    "paired146.json": "b279b80f6486ede923b45f7b82f98bcb5e5cd66aa1ec33e36a52ec18aa7ba943",
    "cells145.bin": "208e3f076ecbc408066f80bbcb4a3f2998797ebf6eaa4e5c5169a0bc2658f8bb",
    "rebuilt146.bin": "d2fadbb987098653dc7e75e989c1473c16fa521aa3dcf453587ea93803a9ac56",
    "corrected146.bin": "de80a8b7e4ba682082e11020a3cc55ca4f047fc0bbfe86a57faadeb6592cd3c9",
    "results146.json": "3c3e8b469886519998d8ad17257b6502a0b3d852868360a7563c5975f410015a",
    "groups147.json": "671be2ba1f57934c999af2ad01c425c10c2a74632e4f5213c7371003a0a9d473",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson144.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    data = source.PARSE(raw["scheduler142.json"])
    prior_replay = host.audit(
        raw["reference.json"],
        source.PARSE(raw["decode138.json"]),
        data,
        raw["splits142.bin"],
    )
    need(
        prior_replay == source.PARSE(raw["comparison142.json"]) == parent["allocator"],
        "foreign scheduler",
    )
    study = history.study(
        data, raw["cells145.bin"], raw["rebuilt146.bin"], raw["corrected146.bin"]
    )
    original = source.PARSE(raw["native145.json"])
    paired = source.PARSE(raw["paired146.json"])
    runs = paired["runs"]
    base = Path(__file__).parent
    probe = restore.harness(
        (base / "dream_cache145.cpp").read_bytes(),
        (base / "dream_pressure146.inc").read_bytes(),
    )
    need(
        study == source.PARSE(raw["results146.json"])
        and study["waves"]["schedule"]
        == prior_replay["schedule"]
        == original["schedule"]
        == paired["schedule"]
        and not any(d[k] for d in (original, paired) for k in ("device", "model"))
        and original["source"] == restore.HARNESS
        and paired["program"] == sha(probe)
        and paired["object_set"] == restore.LINK
        and original["headers"] == paired["headers"]
        and original["result"] == study["stock"]
        and runs["installed"]["library"] == original["libs"]["libllama.so.1"]
        and runs["installed"]["result"] == runs["rebuilt"]["result"] == study["rebuilt"]
        and runs["corrected"]["result"] == study["intervention"]
        and len({run["library"] for run in runs.values()}) == 3
        and runs["rebuilt"]["unit"] != runs["corrected"]["unit"]
        and all(run["expected_failures"] == 160 for run in runs.values()),
        "unverified intervention",
    )
    t = source.PARSE(raw["groups147.json"])
    rows = t["rows"]
    pairs = [r for r in rows if r["prompt"] == 110 and r["widths"] == [2]]
    need(
        t["profile"] == host.check.cov.PROFILE
        and t["metadata"] == original["result"]
        and t["all"] == costs.total(rows)
        and t["pair55"] == costs.total(pairs)
        and len(rows) == len({(r["label"], r["marker"]) for r in rows}) == 152
        and len(pairs) == 12
        and t["segments"] == 192
        and not t["prediction_misses"]
        and all(costs.total([r])["row_or_mixed_ns"] < r["ns"]["q4"] for r in pairs)
        and not t["device_ids_observed"]
        and not t["prospective"]
        and t["gain"] is None
        and t["next"] == "pause"
        and t["training_labels"] == 0,
        "invalid time account",
    )
    return study, t


def diagnose(reports):
    study, t = reports
    pairs = t["pair55"]
    matrix = sum(pairs["ns"][k] for k in ("q4", "q5", "q8", "fix8"))
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["groups147.json"],
        "level": "intervention_in_isolated_cpu_metadata",
        "hypothesis": "discarded_or_failed_prepare_can_change_the_next_absolute_kv_index",
        "mechanism": "saved_head_addressed_by_local_ordinal_instead_of_stream",
        "source": restore.SOURCE,
        "corrected_copy": restore.FIX,
        "arms": ["uninterrupted", "interrupted", "interrupted_reset_and_refill"],
        "intervention": {
            k: {a: b for a, b in study[k].items() if a != "before"}
            for k in ("abandoned", "failed")
        },
        "prefix_removal": {"comparisons": 8, "later": [0, 1, 6], "earlier": [4, 5, 6]},
        "scope": "weightless_hybrid_metadata_only_no_graph_execution",
        "waves": {k: v for k, v in study["waves"].items() if k != "by_wave"},
        "archive": {
            "level": "observation",
            "profile": t["profile"],
            "model": host.check.cov.routes.paired_watch.MODEL_SHA256,
            "device": "RTX A6000",
            "pair55": pairs,
            "by_seed": t["pairs_by_seed"],
            "matrix_ns": matrix,
            "misses": t["prediction_misses"],
            "geometry_revision": "vector_threshold_128_blocks_not_width_16_only",
            "prediction": "row_and_copy_time_smaller_than_q4_in_all_12_pairs",
            "post_hoc": True,
            "physical_kv_confirmed": False,
            "gain": None,
        },
        "unknown": [
            "whether_a_device_prepare_was_interrupted",
            "device_cache_cells",
            "state_values",
            "profiler_loss",
        ],
        "avoid_inference": "a_larger_padded_extent_in_a_pressure_fixture_does_not_explain_cold_pair_latency",
        "training_labels": 0,
        "device_execution": False,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "independent_matrix_and_loss_accounting_before_new_funded_authorized_device_capture",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "slots144_memory",
        "cache145",
        "history146",
        "restore146",
        "state147",
        "cache148_memory",
        "host142",
        "slots141",
        "decode139",
        "decode137",
        "cost138",
        "coverage134",
        "reap115",
        "inner105_sandbox",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "slots144_lesson")
        proof = p.plan.record(db, "slots144_evidence")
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
        for key in ("cache148_evidence", "cache148_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "cache148_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "cache148_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["groups147.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
