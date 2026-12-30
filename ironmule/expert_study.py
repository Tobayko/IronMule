"""Replay both signed structural studies without importing the laboratory.

Caller input is data only. Require the exact curated evidence file and the
caller's digest. A compilation result never grants an activation or budget.
"""

import json
import math
from collections import Counter

from . import expert_header as order
from . import expert_race as race
from . import warp_coefficient as space
from ._experience_store import encode, sha
from .expert_transfer import Action, Label, choices, require

INPUT = "52b133e3d1a0fc314e6c447f73a22ad41325ba3f16bdb52207e234d6a26f7398"


def _parse(a, raw):
    row = Label(
        a,
        raw["code"],
        tuple(raw["sites"]),
        raw["pressure"],
        tuple(raw["lead"]),
        tuple(raw["veto"]),
    )
    require(row.record() == raw)
    return row


def _cohort(raw, key):
    return tuple(
        _parse(a, raw["records"][a.key]) for a in choices(key[1] == "p", key[0])
    )


def _advice(first, now, observed):
    before = sum(min(row.lead) >= 0 and not row.veto for row in first.values())
    singles = [v for v in now.values() if not v.action.program.paired]
    paired = [v for v in now.values() if v.action.program.paired]
    require(
        before == 0
        and len(singles) == len(paired) == 64
        and len(observed) == 128
        and all(type(n) is int and 0 <= n <= 4 for n in observed)
    )
    passed = [r for r in singles if not r.veto]
    survivor = (
        min(passed, key=lambda r: (r.rank[:-1], -min(r.lead), r.action.key))
        if passed
        else None
    )
    blocked = all("lead_pair" in row.veto for row in paired)
    unchanged = not any(observed)
    return {
        "prior_eligible": before,
        "single_eligible": len(passed),
        "paired_eligible": sum(not r.veto for r in paired),
        "isolated_single": survivor.record() if survivor else None,
        "pair_best_minimum_lead": 20 + max(v.lead[1] for v in paired),
        "pair_minimum_required": 20,
        "pair_after_all_copies": observed.count(0),
        "observation": "paired_header_not_advanced"
        if unchanged
        else "mixed_pair_placement",
        "next": "compare_paired_address_lifetimes_and_copy_dependencies"
        if blocked and unchanged
        else "review_evidence",
        "skip": ["repeat_the_same_reordering", "infer_device_time_from_instructions"],
        "physical_cause": None,
        "device_test_allowed": False,
        "activation_allowed": False,
    }


def _evaluate(training, version, current, source=None):
    panels = {}
    groups = {}
    strategies = {}
    for key in race.PANELS:
        rows = _cohort(current, key)
        panel, _ = race.evaluate(
            training, key[1] == "p", key[0], rows, current["slot_ns"]
        )
        panels[key] = panel
        groups[key] = {
            "eligible": panel["eligible"],
            "best": panel["oracle"],
            "images": panel["unique"],
        }
        if source is not None:
            aligned = _cohort(source, key)
            bank = {x.action: x for x in rows}
            for name in (*order.ARMS, order.FIXED):
                purchased, _ = order.run(
                    key, name, aligned, lambda a, ticket, bank=bank: bank[a]
                )
                entry = race.score(purchased, panel["oracle"], current["slot_ns"])
                strategies.setdefault(name, {})[key] = entry
    fixed = race.summarize(panels)["policies"]
    results = {
        name: {
            "area": r["area"],
            "last": {key: q["best"]["8"] for key, q in r["panels"].items()},
            "first_if_successful": {
                key: q["mean_first_if_hit"] for key, q in r["panels"].items()
            },
        }
        for name, r in fixed.items()
    }
    for name, p in strategies.items():
        results[name] = {
            "area": math.fsum(item["area"] for item in p.values()),
            "last": {k: v["best"]["8"] for k, v in p.items()},
            "first_if_successful": {k: v["first"] for k, v in p.items()},
        }
    focus = "order_32" if source is not None else "discount_31"
    proposed = results[focus]
    better = all(
        proposed["area"] > v["area"]
        and all(proposed["last"][k] >= v["last"][k] for k in race.PANELS)
        for name, v in results.items()
        if name != focus
    )
    return {
        "study": version,
        "panels": groups,
        "policies": results,
        "challenger": focus,
        "strict_advantage": better,
        "slot_reservation_ns": current["slot_ns"],
        "slots": list(race.BUDGETS),
        "random_orders": len(race.ORDERS),
        "unit": "best structural savings in instruction sites summed over slots and panels",
    }


def report(payload, expected):
    require(
        type(payload) is bytes
        and 0 < len(payload) <= 1 << 20
        and type(expected) is str
        and sha(payload) == expected == INPUT
    )
    data = json.loads(payload)
    require(
        encode(data) + b"\n" == payload
        and not any(data[k] for k in ("service", "device", "grant", "g2"))
    )
    programs = space.corpus()
    training = tuple(
        _parse(Action(programs[row["action"][7:]], "legacy"), row)
        for row in data["training"]
    )
    race.validate(training)
    panels = data["steps"]
    rows = {}
    for version, entry in panels.items():
        rows[version] = {
            r.action.key: r for g in race.PANELS for r in _cohort(entry, g)
        }
        require(
            len(rows[version]) == 128
            and Counter(t for r in rows[version].values() for t in r.veto)
            == entry["failures"]
        )
    plans = {
        k: _evaluate(training, k, panels[k], panels["mask"] if k == "lift" else None)
        for k in ("mask", "lift")
    }
    advice = _advice(rows["mask"], rows["lift"], data["header"]["scheduled"])
    require(
        advice["isolated_single"]["code"] == data["proof"]["image"]
        and advice["isolated_single"]["action"]
        == panels["lift"]["selected"]["sgc"]["winner"]
    )
    return {
        "scope": data["context"],
        "historical_observations": len(training),
        "replayed": sum(len(r) for r in rows.values()),
        "structural": plans,
        "diagnosis": advice,
        "control_counts": {
            k: {
                "issued": v["delta"].get("issued", 0),
                "global_input": v["delta"].get("global_input", 0),
            }
            for k, v in data["proof"]["primary"].items()
        },
        "projection_words": {k: data["proof"][k] for k in ("actual", "synthetic")},
        "production_labels": 0,
        "device": False,
        "service": False,
        "grant": False,
        "g2": False,
        "ttft": None,
        "tokens_per_second": None,
        "hardware_transfer": None,
        "usd": 0,
    }
