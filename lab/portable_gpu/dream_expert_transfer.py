"""Frozen cross-workload forecast. No selection using the target step."""

import json
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_expert_forecast as model
from .dream_match import need

gpu = model.gpu
RULE = "f411d9dc1fbea31525f61b2f0ada5f5ccbfd6df35e879484349b88acaaa73694"
GAPS = "0bf8cfb005977f97a17ef1f7c5441b289cbea84f087e8fad7b54c16cd7716e16"
FORECAST = "fd7a53255a573a77f4f699042ecc8e9eda114b82874a4aa3a4d249cc1220b2a7"


def contrast(path):
    data = gpu.archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(data) == gpu.archive.CAPTURE, "capture changed")
    result = {}
    with ZipFile(BytesIO(data)) as archive:
        for seed in model.SEEDS:
            group = json.loads(archive.read(f"{seed}-2+14.json"))
            batch = [i for i, b in enumerate(group["batches"]) if b["decode"] == 2]
            need(batch == [11], "unexpected two-token positions")
            b = group["batches"][11]
            need(b["prompt"] == 0 and b["logits"] == 2, "mixed step")
            target = [(group["symbols"][idx], ns) for _, ns, idx in b["events"]]
            copy = gpu.stream(json.loads(archive.read(f"{seed}-copy2.json")), [298])
            need(len(copy) == 8, "copy steps")
            result[str(seed)] = {
                "arrival": [model.rows(step, target) for step in copy[2:]],
                "within": [model.rows(copy[i], copy[i + 1]) for i in (2, 4, 6)],
            }
    return result


def ensemble(source, features):
    need(len(source) == 2 and len(features) == 2, "frozen ensemble")
    first, second = [model.predict(train, *features)[1] for train in source]
    need(first.keys() == second.keys(), "predictors")
    return {
        "unchanged": [Fraction(0)] * 40,
        **{
            k: [Fraction(a + b, 2) for a, b in zip(first[k], second[k], strict=True)]
            for k in first
        },
    }


def check(source, observation):
    need(
        all(
            r["signature"] == observation["signature"]
            and r["indices"] == observation["indices"]
            for r in source
        ),
        "changed graph",
    )
    columns = ensemble(source, (observation["q4"], observation["select"]))
    actual = observation["q5"]
    need(len(actual) == 40 and all(type(v) is int for v in actual), "test rows")
    errors = {
        name: mean(abs(e - y) for e, y in zip(values, actual, strict=True))
        for name, values in columns.items()
    }
    failed = [k for k, v in errors.items() if k != "paired" and v <= errors["paired"]]
    return {
        "mae_ns": {k: float(v) for k, v in errors.items()},
        "failed_against": failed,
        "passed": not failed,
        "estimate_ns": list(map(float, columns["paired"])),
    }


def audit(samples, extra):
    need(
        sha(encode(samples) + b"\n") == GAPS
        and sha(encode(model.evaluate(samples)) + b"\n") == FORECAST,
        "unsealed training",
    )
    need(set(extra) == set(samples), "missing target")
    outcomes = []
    for i, held in enumerate(model.SEEDS):
        source = model.SEEDS[1 - i]
        test = extra[str(held)]
        need(
            set(test) == {"arrival", "within"}
            and len(test["arrival"]) == 6
            and len(test["within"]) == 3,
            "transfer coverage",
        )
        row = {"source": source, "held": held}
        for kind in ("arrival", "within"):
            trials = [check(samples[str(source)], obs) for obs in test[kind]]
            row[kind] = {"trials": trials, "all": all(t["passed"] for t in trials)}
        outcomes.append(row)
    arrival, within = [
        all(t[kind]["all"] for t in outcomes) for kind in ("arrival", "within")
    ]
    return {
        "protocol": RULE,
        "gaps": sha(encode(extra)),
        "targets": outcomes,
        "independent_devices": 1,
        "arrival_waves": len(outcomes),
        "arrival_supported": arrival,
        "within_supported": within,
        "all_contrasts": arrival and within,
        "learning_promotion": False,
    }
