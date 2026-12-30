"""Isolate changes to the selector's own behavior on two sealed histories.

The observations are reused counterfactually. Unit counts remain clustered
by study. This can only explain decisions in this deterministic replay.
"""

import json
from math import fsum

from ironmule import trial_audit as audit
from ironmule import trial_feedback as feedback
from ironmule import trial_window as paced
from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster
from ironmule.trial_portfolio import Portfolio

from .dream_match import need
from .dream_pairs494_counters import same, unpack

MATERIAL = {
    "plan645.md": "464957e5254b088f89cd213169db51f2cb22170bc0cec0d638fee32c153913ef",
    "study598-inspect.json": "3504537530b5f82c7e3233b673ff8435a5a9b22935feeb50e4b7b896a6314e56",
    "search598-inspect.z": "50659e76ce762b5f4e32bacd0b4471be503ddf575c1f9e2ae1421461ba98389b",
    "study644.json": "ef092b584a94d7074866f34ea4f21596991c92965d52e2bafc01f6f53fd56fd7",
    "history643.z": "27bc6a49eeede8141c0d1b3dfaa64d70c11cfac37f1ba488da193d68b1a84eb9",
}
FILES = {
    "address": ("study598-inspect.json", "search598-inspect.z"),
    "compact": ("study644.json", "history643.z"),
}
CONTROLS = {15: "dream", 1: "ranking", 14: "recent"}
TIME = paced.Window(4, 2_000_000_000, 3_000_000_000)
SLOTS = paced.Window(4, 2_000_000_000, 8_000_000_000)


def frozen(raw, name):
    need(
        name in FILES and all(sha(raw[k]) == v for k, v in MATERIAL.items()),
        "changed experiment history",
    )
    src, p = FILES[name]
    spec, studies = audit._records(raw[src], MATERIAL[src])
    record = json.loads(unpack(raw[p]))
    need(
        spec["charge"] == "inspect"
        and spec["slot_ns"] == TIME.cap_ns
        and spec["setup_ns"] == 24_000_000_000
        and len(record["studies"]) == len(studies),
        "different cost contract",
    )
    checks = {}
    for part in record["studies"]:
        columns = (
            part["calls"]
            if name == "address"
            else [part["review"]["trial"]]
            if part["review"]
            else []
        )
        for panel in columns:
            key = panel["name"]
            need(key not in checks, "repeated validation unit")
            checks[key] = {
                mode: panel["purchases"][mode]["selected"] for mode in CONTROLS.values()
            }
    need(
        set(checks) == {s.name for group in studies[1:] for s in group},
        "missing recorded order",
    )
    return spec, studies, checks


def _evaluate(panel, models, reference):
    labels = panel.results
    menu = tuple(r.proposal for r in labels)
    before = [(h.state, h.model.commitment, h.losses) for h in models]
    rows = []
    for mask in range(16):
        issued = {}

        def purchase(index, ticket, visited=issued):
            need(
                index not in visited and ticket not in visited.values(),
                "duplicated inspection",
            )
            visited[index] = ticket
            return labels[index]

        sample = feedback.episode(models[mask & 1], menu, mask, purchase)
        order = tuple(sample["order"])
        need(tuple(issued) == order and len(order) == len(labels), "lost decision")
        if mask in CONTROLS:
            same(list(order), reference[CONTROLS[mask]])
        slot = paced.evaluate(labels, SLOTS, order)
        timed = paced.evaluate(labels, TIME, order)
        passed = [j + 1 for j, k in enumerate(order) if labels[k].passed]
        need(timed[1] <= slot[1] and timed[0] <= slot[0], "unequal cost comparison")
        rows.append(
            {
                "mask": mask,
                "order": list(order),
                "first": passed[0] if passed else None,
                "trace": sha(encode(sample)),
                "slot": int(slot[0]),
                "timed": int(timed[0]),
                "used": timed[1],
                "ns": panel.setup_ns + timed[2],
                "loss": fsum(item[2] for item in sample["steps"]) / len(labels),
                "brier": fsum(item[3] for item in sample["steps"]) / len(labels),
            }
        )
    need(
        before == [(h.state, h.model.commitment, h.losses) for h in models],
        "contaminated prior",
    )
    return {
        "name": panel.name,
        "options": len(menu),
        "target": [i for i, r in enumerate(labels) if r.passed],
        "rows": rows,
    }


def evaluate(raw, name):
    doc, groups, checks = frozen(raw, name)

    def fresh():
        return Portfolio(
            Forecaster(doc["domain"], doc["features"], doc["criteria"], TIME.cap_ns)
        )

    prior = fresh()
    recent = None
    clusters = []
    for group in groups:
        if recent:
            clusters.append(
                [_evaluate(p, (recent, prior), checks[p.name]) for p in group]
            )
        key = sha(encode([p.design() for p in group]))
        labels = tuple(p.results for p in group)
        prior.study(key, labels)
        recent = fresh()
        recent.study(key, labels)
    return {
        "name": name,
        "clusters": clusters,
        "samples": len(prior.model.rows),
        "state": prior.state,
        "held_out": sum(len(g) for g in groups[1:]),
        "device": False,
        "grant": False,
        "service": False,
    }


def _effect(panels, metric):
    totals = tuple(sum(p["rows"][m][metric] for p in panels) for m in range(16))
    contrasts = feedback.contrasts(totals)
    direct = {}
    for i, axis in enumerate(feedback.AXES):
        other = 15 ^ (1 << i)
        direct[axis] = {
            "gains": [
                p["name"]
                for p in panels
                if p["rows"][15][metric] > p["rows"][other][metric]
            ],
            "losses": [
                p["name"]
                for p in panels
                if p["rows"][15][metric] < p["rows"][other][metric]
            ],
            "net": totals[15] - totals[other],
        }
    return {
        "hits": list(totals),
        "differences": contrasts,
        "full_policy_effect": direct,
    }


def summarize(record):
    blocks = record["clusters"]
    panels = [p for group in blocks for p in group]
    active = [p["name"] for p in panels if p["target"]]
    need(
        len(panels) == record["held_out"] and all(len(p["rows"]) == 16 for p in panels),
        "unbalanced replay",
    )
    outcomes = {key: _effect(panels, key) for key in ("slot", "timed")}
    return {
        "rows": len(panels),
        "clusters": len(blocks),
        "eligible": active,
        "active_clusters": sum(any(p["target"] for p in group) for group in blocks),
        "effects": outcomes,
        "costs": [sum(p["rows"][m]["ns"] for p in panels) for m in range(16)],
        "rank_shifts": {
            p["name"]: [v["first"] for v in p["rows"]] for p in panels if p["target"]
        },
        "trace": sha(encode(record)),
        "counterfactual_only": True,
        "conclusions": "archived_selector_decisions",
        "added_samples": 0,
        "adopt": False,
        "recommendation": "pause",
        "device": False,
        "grant": False,
        "service": False,
    }
