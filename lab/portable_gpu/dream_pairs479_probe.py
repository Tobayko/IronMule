"""Identify the missed short pair and test a different communication rule."""

import json

from ironmule import expert_probe as probe
from ironmule._experience_store import encode, sha

from . import dream_pairs478_profile as old
from .dream_match import need

same = old.same
FIX = "6a41fd3561fcd5cdf4a67397859b726a986b607ecefacda1b6d8cada4176453d"
PLAN = "41ab4170e2c61f6cacb64ce66f99ecaa99a828b354e243df949b41ef91626755"


def baseline(raw):
    need(
        sha(raw["fixed478.json"]) == FIX and sha(raw["plan479.md"]) == PLAN,
        "unknown freeze",
    )
    f = json.loads(raw["fixed478.json"])
    for k, name in (
        ("results", "decision478"),
        ("activity", "activity478"),
        ("source", "before478"),
        ("inputs", "input478"),
    ):
        same(f[k], sha(raw[name + ".json"]))
    doc = old.discovery(raw)
    same(doc, json.loads(raw["input478.json"]))
    earlier = old.evaluate(doc)
    same(earlier, json.loads(raw["decision478.json"]))
    same(
        {**earlier, "stored": False, "input_sha256": f["inputs"]},
        json.loads(raw["advice478.log"]),
    )
    need(
        f["choice"] == earlier["choice"] == "single_1_1"
        and earlier["next"] == "pause"
        and f["history"] == old.SEAL
        and not f["hidden_open"],
        "changed first decision",
    )
    return doc, earlier


def extract(doc, split):
    result = []
    for r in doc["observations"]:
        if r["split"] == split and r["width"] == 8:
            result.extend(tuple(c) for c in r["layers"])
    return result


def intervention(raw):
    doc, earlier = baseline(raw)
    summary = probe.summary(extract(doc, "discovery"))
    rule = probe.PAIR.name
    measurements = summary["data"]
    errors = [
        i
        for i, r in enumerate(measurements)
        if r["arms"]["all_pair"] >= r["arms"]["no_probe"]
    ]
    change = [r["arms"]["no_probe"] - r["arms"]["all_pair"] for r in measurements]
    prev = earlier["comparisons"][rule]
    other = [(v["wins"], k) for k, v in earlier["comparisons"].items() if k != rule]
    need(
        len(measurements) == 12
        and sum(change) == prev["saved"]
        and len(errors) == 1
        and max(x[0] for x in other) < prev["wins"] == 11
        and change[errors[0]] == -196256,
        "failure not isolated",
    )
    return {
        "hypothesis": rule,
        "previous": FIX,
        "plan": PLAN,
        "decision": "evaluate_offline" if summary["all_lower"] else "pause",
        "scope": "model_derived_cpu_routing_not_GPU_activity",
        "discovery": summary,
        "baseline_miss": errors[0],
        "model_prediction": "positive_on_each_55_pair",
        "counterfactuals": ("single vs grouped", "each lane vs one per warp"),
        "unknowns": ["device_latency", "coalescing", "cache", "hardware_transfer"],
        "permission": False,
        "credit": None,
        "g2": False,
        "adopt": False,
    }


def check(raw, selection, held):
    same(intervention(raw), selection)
    doc = old.discovery(raw)
    first = extract(doc, "discovery")
    historical = extract(doc, "check")
    later = extract(held, "check")
    need(
        len(historical) == 24
        and len(first) == 24
        and later
        and not (set(first) & set(later)),
        "training and test overlap",
    )
    pooled = probe.summary(later)
    groups = {}
    for i, rec in enumerate(held["observations"]):
        need(
            rec["width"] == 8
            and rec["split"] == "check"
            and all(sum(h) == 8 * sum(rec["lengths"]) for h in rec["layers"]),
            "unsupported transfer",
        )
        part = probe.summary([tuple(h) for h in rec["layers"]])
        groups[str(i)] = {
            "lengths": rec["lengths"],
            "input": rec["input"],
            "full": part["all_lower"],
            "failed": part["losses_or_ties"],
            "min": part["worst"],
            "saved": part["saved"],
            "original": part["original"],
        }
    specifically = [i for i, r in groups.items() if r["lengths"] == [55, 55]]
    need(specifically, "no matched pair")
    earlier = probe.summary(historical)
    return {
        "design": sha(encode(selection)),
        "panel": sha(encode(held)),
        "diagnostic_only": True,
        "old_checks": earlier,
        "maps": pooled,
        "by_case": groups,
        "predicted_cases": specifically,
        "missed": [s for s in specifically if not groups[s]["full"]],
        "all_shapes": earlier["all_lower"] and pooled["all_lower"],
        "unaffected_widths": sum(
            len(r["layers"]) for r in doc["observations"] if r["width"] != 8
        ),
        "hardware_verified": False,
        "ttft": None,
        "adopt": False,
        "g2": False,
    }
