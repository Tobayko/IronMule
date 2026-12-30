"""Paired forecasts and interventions on disassembled programs.

Rebuild each 2x2x2 contrast from the same observation per cell. A partial
cube is a recorded gap, never evidence for a conditional effect. Static
counts do not enter the serving policy or an elapsed-time reward.
"""

from collections import Counter
from itertools import combinations

from ironmule import matrix_experiment
from ironmule._experience_store import encode, sha

from . import dream_warp436_audit as audit
from .dream_match import need

planner = audit.policy
ARMS = planner.PARENTS + planner.ARMS
AXES = ("loop_sites", "registers", "shared_bytes", "shared_waves", "extra_bank_rounds")
FORECAST = (
    "shared_bytes",
    "shared_waves",
    "shuffle_sites",
    "producer_conversions",
    "consumer_conversions",
)
METRICS = tuple(
    dict.fromkeys(
        AXES + FORECAST + ("instructions", "before", "matrix_loads", "scalar_loads")
    )
)
ROUTES = ("s", "f", "h")
INDEX = ("prologue", "inside", "distinct")


def cost(image):
    need(
        image["dynamic_execution"] is False
        and image["qualified"] is False
        and image["elapsed_ns"] is None,
        "foreign timing",
    )
    if image["unresolved"]:
        return None
    data = {k: image[k] for k in METRICS}
    indexes = image["index_sites"]
    need(
        set(indexes) == set(INDEX)
        and indexes["prologue"] + indexes["inside"] == indexes["distinct"],
        "bad index accounting",
    )
    data |= {"index_" + k: indexes[k] for k in INDEX}
    need(
        all(type(v) is int and v >= 0 for v in data.values())
        and 0 < data["before"] < data["loop_sites"] < data["instructions"]
        and data["shared_waves"] >= data["extra_bank_rounds"]
        and image["local_stores"] == image["local_loads"] == image["forks"] == 0,
        "bad static cost",
    )
    return data


def _name(path, transport, owner):
    return path if transport == "s" and owner == 0 else f"{path}{transport}{owner}"


def _cross(a, b, table):
    # r changes the right operand, o transfers row ownership, t changes transport.
    links = {}
    for i, base in enumerate(planner.PARENTS):
        for j in (0, 1):
            for k, transport in enumerate((a, b)):
                label = ("r" * i + "o" * j + "t" * k) or "base"
                links[label] = _name(base, transport, j)
    missing = [key for key in links.values() if table[key] is None]
    study = (
        None
        if missing
        else matrix_experiment.factorial(
            {k: table[arm] for k, arm in links.items()}, "rot", "base"
        )
    )
    return {"link": links, "missing": missing, "static_effects": study}


def _losses(design, table):
    errors = {}
    counts = Counter()
    for arm in planner.ARMS:
        spec = design["cases"][arm]
        rule = spec["prediction"]
        observed = table[arm]
        need(
            set(rule) == set(FORECAST) | {"fewer_index_ops", "nanoseconds"}
            and rule["nanoseconds"] is None
            and all(type(rule[k]) is int and rule[k] >= 0 for k in FORECAST),
            "different forecast",
        )
        measures = {}
        for key in FORECAST:
            diff = observed[key] - rule[key] if observed is not None else None
            measures[key] = {
                "target": rule[key],
                "error": diff,
                "met": None if diff is None else diff == 0,
            }
        other = spec["other_owner"]
        need(
            (
                rule["fewer_index_ops"] is True
                and other == arm[:-1] + "0"
                and arm.endswith(("f1", "h1"))
            )
            or (
                rule["fewer_index_ops"] is None
                and other is None
                and not arm.endswith(("f1", "h1"))
            ),
            "wrong index control",
        )
        if other is not None:
            peer = table[other]
            delta = (
                observed["index_distinct"] - peer["index_distinct"]
                if observed is not None and peer is not None
                else None
            )
            measures["index_distinct"] = {
                "target": "strictly_fewer",
                "reference": other,
                "difference": delta,
                "met": None if delta is None else delta < 0,
            }
        counts.update(
            "unresolved" if c["met"] is None else "exact" if c["met"] else "miss"
            for c in measures.values()
        )
        errors[arm] = measures
    need(sum(counts.values()) == 54, "incomplete predictions")
    return {
        "comparisons": errors,
        "counts": {k: counts[k] for k in ("exact", "miss", "unresolved")},
    }


def _dominates(a, b):
    return all(a[k] <= b[k] for k in AXES) and any(a[k] < b[k] for k in AXES)


def summarize(design, images):
    need(
        set(images) == set(ARMS) and set(design["cases"]) == set(planner.ARMS),
        "missing observation",
    )
    table = {arm: cost(images[arm]) for arm in ARMS}
    need(all(table[k] for k in planner.PARENTS), "missing control")
    usable = {k: v for k, v in table.items() if v is not None}
    dominated = {
        b: [a for a in usable if _dominates(usable[a], item)]
        for b, item in usable.items()
    }
    return {
        "images": images,
        "forecasts": _losses(design, table),
        "interactions": {
            a + "_to_" + b: _cross(a, b, table) for a, b in combinations(ROUTES, 2)
        },
        "dimensions": list(AXES),
        "dominated_by": dominated,
        "unchecked": {
            k: images[k]["unresolved"] for k, v in table.items() if v is None
        },
        "static_frontier": [k for k, others in dominated.items() if not others],
        "forecast_extent": "compiler_counts_and_modeled_traffic",
        "unit": "SM86_program",
        "triggered_service_change": False,
        "elapsed_device_ns": None,
        "training_labels": 0,
        "adopt": False,
        "g2": False,
    }


def review(raw):
    need(
        all(sha(raw[k]) == pin for k, pin in audit.CONTROLS.items()),
        "changed archived image",
    )
    records = audit.evidence.replay(raw)
    design = planner.plan(raw)
    rows = {arm: audit.one(raw, design, arm) for arm in ARMS}
    return {
        "schema": "ironmule.warp-intervention/1",
        "receipts": records,
        "assignment": sha(encode(design)),
        "analysis": summarize(design, rows),
        "execution_scope": "isolated_toolchain_and_host_model_only",
        "generations": [],
        "inference_rate": None,
        "ttft": None,
        "launch_authorized": False,
        "activation_allowed": False,
        "device_execution": False,
        "watcher_updates": 0,
        "usd": 0,
        "g2": False,
    }
