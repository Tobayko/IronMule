"""Replay and learn from complete, independently anchored CPU experiments.

This uses the product's numerical learner and verified local experience store,
with a separate research domain. It never advances a serving champion. Cache
only reproducible observations. Refit from verified inputs on every restart.
"""

from __future__ import annotations

from pathlib import Path

from ironmule import performance_audit as review
from ironmule import performance_learning as learn
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import recurrent_assessment as audit
from . import recurrent_bounds as bounds
from . import recurrent_feedback as feedback
from . import recurrent_learning as selection
from . import recurrent_panel as p
from . import recurrent_receipts as receipts
from . import recurrent_review as r

INITIAL = "5d016a066850ca1c1a7c6bc96e4767fff637d32e8362d2720016b9976ecbab7b"
PLAN = "f4e8caeed6f6ea772ec7dfb7384046b2c0f55f35d7b2ecd03df84ec22387b04d"
FORECAST = "26dda244e70b5fa39b64412e35d52654406e25f4d7cff6f5d0a936bbd96daf3f"
KIND = "dream.hybrid.cpu/1"
AXES = tuple(f"{i}/{load}/{key}" for i in range(2) for load in learn.LOADS for key in feedback.AXES)
need = p.require
digest = feedback.digest


def inputs(root):
    """Gather exactly the predeclared panels. Ignore no extra measurements."""
    root = Path(root)
    return {
        "cal": receipts.members(root / "cal", 26),
        "unseen": receipts.members(root / "unseen", 62),
        "transfer": receipts.members(root / "transfer", 82),
        "initial": receipts.document(root / "initial-training.json", 65536, INITIAL),
        "plan": receipts.document(root / "transfer-plan.json", 65536, PLAN),
        "forecast": receipts.document(root / "forecast.json", 65536, FORECAST),
    }


def before(records, tok):
    """Rebuild the transfer forecast without access to any transfer observations."""
    initial, plan = records["initial"], records["plan"]
    need(digest(initial) == INITIAL and digest(plan) == PLAN, "predeclared splits")
    cal = r.read(records["cal"], tok, "calibration", 4, anchors=r.CALIBRATION)
    x = r.read(records["unseen"], tok, "unseen", 6, anchors=r.UNSEEN)
    h = records["unseen"]["start.json"]
    teacher = selection.fit(cal, tok.eos_token_ids)
    need(h["source"] == initial["source"] and encode(h["plan"]) == encode(initial["plan"])
         and encode(teacher) == encode(initial["decision"]), "training mismatch")
    forecast = feedback.forecast(teacher, h["hardware"], initial, plan, x, r.UNSEEN)
    need(digest(forecast) == FORECAST and encode(forecast) == encode(records["forecast"]), "stale forecast")
    return cal, x, h, teacher, forecast


def evaluate(records, tok, transfer_pins):
    need(set(records) == {"cal", "unseen", "transfer", "initial", "plan", "forecast"}, "panels")
    cal, x, h, teacher, forecast = before({k: records[k] for k in ("cal", "unseen", "initial", "plan", "forecast")}, tok)
    panel = records["transfer"]
    t = panel["start.json"]
    need(t["hardware"] == h["hardware"] == records["cal"]["start.json"]["hardware"]
         and encode(records["plan"]) == encode({"design": t["plan"], "source": t["source"]})
         and records["cal"]["end.json"]["time_ns"] < h["time_ns"]
         and records["unseen"]["end.json"]["time_ns"] < t["time_ns"], "experimental lineage")
    y = r.read(panel, tok, "transfer", 6, anchors=transfer_pins)
    results = {"calibration": audit.evaluate(cal)}
    learner = None
    for phase, data, head, split, pred in (
        ("unseen", x, h, r.UNSEEN, "initial"), ("transfer", y, t, transfer_pins, "transfer")
    ):
        signal = feedback.signal(head["plan"], head["source"], head["hardware"], teacher)
        if learner is None:
            learner = learn.Learner(signal)
        estimate = learner.predict(signal, baselines=True)
        need(encode(estimate) == encode(forecast[pred]), "prediction drift")
        observed = feedback.effect(signal, data, split)
        diagnosis = review.diagnose(estimate, observed, AXES)
        scores = feedback.score(estimate, observed)
        learner.observe((observed,))
        results[phase] = {
            "audit": audit.evaluate(data), "bottlenecks": bounds.report(data),
            "forecast": estimate, "forecast_post_hoc": phase == "unseen", "diagnosis": diagnosis,
            "effect": observed.wire(), "scores": scores, "trained_state": learner.state,
            "sources": head["source"], "pins": split, "permission": False, **p.DENY,
        }
    need(len(learner.rows) == 2 and len(learner.devices) == 1, "training history")
    return {
        **results, "axes": AXES, "teacher": teacher, "state": learner.state,
        "domain": feedback.DOMAIN, "hardware": h["hardware"], "outcome": "pause",
        "qualification_generation": None, "watcher_vote": None, **p.DENY,
    }


def _steps(bundle, result):
    """Evidence must precede its hypothesis, outcomes and final commit marker."""
    yield "archive", {"bundle": digest(bundle)}, {"archive.json": encode(bundle)}
    yield "calibration", {"selection": result["teacher"]}, {"audit.json": encode(result["calibration"])}
    for stage in ("unseen", "transfer"):
        phase = result[stage]
        yield stage, {
            "before": phase["forecast"]["state"], "after": phase["trained_state"],
            "hypothesis": "reduce_serial_decode" if stage == "unseen" else "anchor_continuations_share_prefill",
            "post_hoc": phase["forecast_post_hoc"], "error": phase["scores"]["losses"],
            "outcome": phase["diagnosis"]["direction"], "follow_up": phase["diagnosis"]["next_check"],
            "cause": None, "trial": phase["scores"]["trial"],
        }, {"observations.json": encode(phase)}
    yield "commit", {"state": result["state"], "outcome": result["outcome"], "audit": digest(result)}, {}


def _scope(pin):
    return {"schema": KIND, "archive": pin, "domain": feedback.DOMAIN, "model": p.trace.probe.MODEL,
            "board": "EPYC-9V74", "research_only": True, **p.DENY}


def _prefix(memory, pin, bundle, result, *, append):
    scope = _scope(pin)
    records = list(memory.entries(kind=KIND, scope=scope))
    steps = list(_steps(bundle, result))
    need(len(records) <= len(steps) and (append or len(records) == len(steps)), "incomplete or forked experience")
    parents = []
    for i, (name, data, blobs) in enumerate(steps):
        payload = {"stage": name, **data, "origin_type": "archived_cpu", "permission": False, **p.DENY}
        if i < len(records):
            row = records[i]
            need(not row["imported"] and encode(row["payload"]) == encode(payload)
                 and row["dependencies"] == parents
                 and row["artifacts"] == {k: sha(v) for k, v in blobs.items()}, "foreign or stale experience")
            key = row["id"]
        else:
            key = memory.append(KIND, scope, payload, dependencies=parents, artifacts=blobs)
        parents = [key]
    memory.verify()
    return parents[0]


def remember(root, bundle, *, pin, transfer_pins):
    """Verify all data before writes. An interrupted prefix may be completed idempotently."""
    result = receipts.verify(bundle, pin, lambda data, tok: evaluate(data, tok, transfer_pins))
    return _prefix(Memory(root), pin, bundle, result, append=True)


def resume(root, *, pin, transfer_pins):
    """Return only advisory evidence. Reject missing, imported or stale branches."""
    memory = Memory(root)
    records = list(memory.entries(kind=KIND, scope=_scope(pin)))
    need(len(records) == 5 and not any(x["imported"] for x in records), "uncommitted local study")
    raw = memory.read_artifact(records[0]["id"], "archive.json")
    need(sha(raw) == pin, "changed study")
    import json

    bundle = json.loads(raw)
    result = receipts.verify(bundle, pin, lambda data, tok: evaluate(data, tok, transfer_pins))
    key = _prefix(memory, pin, bundle, result, append=False)
    return key, result
