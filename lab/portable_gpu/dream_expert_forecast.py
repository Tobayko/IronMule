"""Cross-seed retrospective error audit of aligned CUPTI expert projections."""

import json
from fractions import Fraction
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_match_gpu as gpu
from .dream_match import need

SEEDS = (44021, 44117)
RULE = "7474efe35bec178c7ca30e5e314a25eae3f191dcb8935e00a0b9aca15cac8ba0"


def rows(copy, mixed):
    check = gpu.align(copy, mixed)

    def kind(sym):
        return "select" if "topk_moe_cuda<256, false>" in sym[0] else gpu.group(sym)

    events = [
        (kind(sym), j, b - a)
        for j, ((sym, a), (_, b)) in enumerate(zip(copy, mixed, strict=True))
        if kind(sym) in ("select", "q4", "q5")
    ]
    need([v[0] for v in events] == ["select", "q4", "q5"] * 40, "layer alignment")
    data = {
        name: [ns for k, _, ns in events if k == name]
        for name in ("select", "q4", "q5")
    }
    need(
        all(sum(data[k]) == check["delta_ns"][k] for k in ("q4", "q5")), "sum mismatch"
    )
    return {
        "signature": check["signature"],
        "indices": [i for _, i, _ in events],
        **data,
    }


def table(path):
    gpu.archive.verify_archive(path)
    blob = gpu.archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(blob) == gpu.archive.CAPTURE, "capture changed")
    result = {}
    with ZipFile(BytesIO(blob)) as z:
        for seed in SEEDS:
            copy = gpu.stream(json.loads(z.read(f"{seed}-copy2.json")), [298])
            mixed = gpu.stream(json.loads(z.read(f"{seed}-tail2.json")), [55, 26])
            need(len(mixed) == 2 and len(copy) == 8, "prefix")
            result[str(seed)] = [
                rows(c, m) for c, m in zip(copy[:2], mixed, strict=True)
            ]
    return result


def line(x, y):
    # Keep ties and half-ties exact when comparing controls.
    need(len(x) == len(y) == 40 and all(type(n) is int for n in x + y), "training rows")
    slopes = [
        Fraction(y[i] - y[j], x[i] - x[j])
        for i, j in combinations(range(40), 2)
        if x[i] != x[j]
    ]
    slope = median(slopes) if slopes else Fraction(0)
    intercept = median([b - slope * a for a, b in zip(x, y, strict=True)])
    return slope, intercept


def predict(train, q4, select):
    need(
        len(q4) == len(select) == 40 and all(type(v) is int for v in q4 + select),
        "features",
    )
    y = train["q5"]
    fit = line(train["q4"], y)
    alt = line(train["select"], y)
    columns = {
        "median": [median(list(map(Fraction, y)))] * 40,
        "ordinal": y.copy(),
        "top_k": [alt[0] * x + alt[1] for x in select],
    }
    for r in range(0, 40, 4):
        columns["paired" if not r else f"shift_{r}"] = [
            fit[0] * x + fit[1] for x in q4[r:] + q4[:r]
        ]
    return fit, columns


def score(train, held):
    need(
        train["indices"] == held["indices"] and train["signature"] == held["signature"],
        "architecture drift",
    )
    fit, columns = predict(train, held["q4"], held["select"])
    y = held["q5"]
    need(len(y) == 40 and all(type(v) is int for v in y), "test rows")
    losses = {
        label: sum((abs(b - a) for a, b in zip(values, y, strict=True)), Fraction(0))
        / 40
        for label, values in columns.items()
    }
    failed = [k for k, v in losses.items() if k != "paired" and v <= losses["paired"]]
    return {
        "slope": float(fit[0]),
        "intercept_ns": float(fit[1]),
        "estimate_ns": list(map(float, columns["paired"])),
        "mae_ns": {k: float(v) for k, v in losses.items()},
        "failed_against": failed,
        "passed": fit[0] > 0 and not failed,
    }


def evaluate(samples):
    need(
        set(samples) == set(map(str, SEEDS))
        and all(len(v) == 2 for v in samples.values()),
        "fold coverage",
    )
    tests = []
    for i, held in enumerate(SEEDS):
        source = SEEDS[1 - i]
        for n in range(2):
            train = samples[str(source)][n]
            target = samples[str(held)][n]
            tests.append(
                {"train": source, "held": held, "step": 1 + n, **score(train, target)}
            )
    return {
        "capture": gpu.archive.CAPTURE,
        "protocol": RULE,
        "gaps": sha(encode(samples)),
        "checks": tests,
        "exceeds_all_controls": all(t["passed"] for t in tests),
        "causal": False,
        "prospective": False,
        "service": False,
    }
