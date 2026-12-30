"""Retain the rejected next-control forecast without admitting a performance label."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_drift217 as drift
from . import dream_drift218 as wave
from . import dream_drift219 as model
from . import dream_packet216_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "2201e31c27e3641d9b0c23be70fc196dccbd834eb2251a983de78212a680f0b7"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "metrics215.json",
        "reasons215.json",
        "direct-left.txt",
        "direct-right.txt",
        "direct-blind.txt",
        "transport214.json",
        "plan213.json",
        "forecast.json",
        "ranks201.bin",
        "source201.json",
        "reference.json",
    )
}
PINS = {
    "pre217.md": "21c76dd79e855f2aa760856b672471361c1d368b495baa3add5cdfc4e4445b44",
    "forecast-plan.md": "0a9ddad013bb057cf4dfe34ba392a4cc5e6455d17c9813990708d42ea31d7aad",
    "lesson216.json": "baea5d86faf062900edd8b4dc5f7428b5631cdfc397c91545876c2a04b101d01",
    "replay172.txt": "ffb83d9c011875900d7ced735987af120cfbc5af83fafe5318b3cdc30331eb07",
    "receipts169.json": "240f48663e6b9220374ca0772049265bc4c2479957f76790372bd17fcdc6171f",
    "pairs217.z": "f46764010fccbefd353bb50b28fe1d460885c3bc4bf34b56ce9cac691c2fbe76",
    "timing217.json": "b6fb74dc51f0f4863c098961308c319db5955187d768c38386f3e9e4b2ae08f2",
    "controls218.z": "2d71352fa079c2621df450c1e373f3a8da00c2537b3ad83a866aac2a674571b6",
    "position218.json": "47b579f148a18ed178867113f0856230faca410621972437b1f0ec298988a809",
    "frozen219.json": "a69d2211dad2b1582a31ce60a0526cf7ec8ff49177a0db957840d320134fcde7",
    "forecasts219.z": "80f11baeedaa04da2e8fce83929c3ff5810ee81b3655ae1ce093a2f097b5821a",
    "evaluation219.json": "9d3022ae48d42697440380169787928d06cf62177d3b35d564940386450f8673",
}
OTHER = prior.OTHER | {
    "tests/engine/test_dream_drift217.py": "051be12afb669ea9591476f86660f54bfda82e3980cb8e777c9c51830aee99d3"
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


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

    parent = parse("lesson216")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["metrics215.json"]
        and parent["max_proposals"] == 0,
        "stale diagnosis",
    )
    sessions = {s: drift.series(raw, s) for s in drift.STAGES}
    accepted = {
        "direct-" + s + ".txt": raw["direct-" + s + ".txt"] for s in drift.study.PHASES
    }
    trial = prior.analysis.evaluate(
        {s: accepted["direct-" + s + ".txt"] for s in drift.study.PHASES},
        parse("forecast"),
        raw["ranks201.bin"],
        raw["source201.json"],
    )
    reason = prior.analysis.reasons(trial.pop("series"))
    need(
        digest(trial) == INPUTS["metrics215.json"]
        and digest(reason) == INPUTS["reasons215.json"]
        and not trial["qualifies"]
        and trial["training_labels"] == 0,
        "changed prior scores",
    )
    paired = {s: [drift.effects(item) for item in rows] for s, rows in sessions.items()}
    timing = drift.summarize(paired)
    position = wave.diagnose(sessions)
    forecast = model.audit(raw, parse("frozen219"))
    for data, archive in (
        (paired, "pairs217.z"),
        (position.pop("probes"), "controls218.z"),
        (forecast.pop("records"), "forecasts219.z"),
    ):
        need(encode(data) == zlib.decompress(raw[archive]), "changed detail")
    for result, key in (
        (timing, "timing217"),
        (position, "position218"),
        (forecast, "evaluation219"),
    ):
        need(digest(result) == PINS[key + ".json"], "changed diagnostic")
    return parent, timing, position, forecast


def diagnose(reports):
    parent, timing, position, forecast = reports
    need(
        timing["triples"] == 216
        and timing["all_pairs"]["count"] == 648
        and timing["unchanged_scores"]
        and not position["causal"]
        and not position["correction_ns"]
        and forecast["predictions"] == 176
        and not forecast["affects_qualification"]
        and not forecast["retain_forecaster"],
        "inconsistent replay",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["evaluation219.json"],
        "level": "retrospective_cpu_controls_only",
        "hypothesis": "thread_skew_adds_out_of_sample_predictive_value_for_next_control",
        "observation": "ridge_error_above_last_warmup_in_all_three_archives",
        "held_110": timing["held_B"]["110"],
        "position": position["summary"],
        "control_error_ppb": {
            s: r["macro_ppb"] for s, r in forecast["reports"].items()
        },
        "isolated_only": True,
        "excluded_transport": parent["excluded_transport"],
        "forecast_rejected": [*parent["forecast_rejected"], "ridge_AA_219"],
        "skip": [
            *parent["skip"],
            "infer_cpu_drift_from_worker_skew_or_correct_acceptance_times",
        ],
        "unresolved": parent["unresolved"]
        + ["elapsed_gap_vs_intervening_work_vs_host_activity"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "independent_diagnostic_evidence_before_reopening_any_performance_search",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "drift220_memory",
        "drift217",
        "drift218",
        "drift219",
        "worker160",
        "stream172_memory",
        "origin212_memory",
        "packet213",
        "packet213_build",
        "packet214",
        "packet214_worker",
        "packet215",
        "packet216_memory",
        "stream169",
        "stream170",
        "stream171",
        "ggml161_build",
        "ggml162",
        "support201",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "packet216_lesson")
        proof = p.plan.record(db, "packet216_evidence")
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
        for key in ("drift220_evidence", "drift220_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "drift220_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "drift220_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["evaluation219.json"] and encode(identity) == encode(INPUTS),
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
