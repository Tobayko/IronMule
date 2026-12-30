"""Fit only to unreplicated V88 prompts, withholding entire inputs for partition selection."""

import json
from fractions import Fraction
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_router_memory as memory
from .dream_match import need

POINTS = tuple(product(range(3), range(55), range(8)))
RULES = {
    "pooled": (),
    "layer": (0,),
    "token": (1,),
    "layer_token": (0, 1),
    "rank": (0, 1, 2),
}
PARENT = "8f757049e8a9f01c87a7245d58a997dd80c030f23791e0d7d1ce08caac0d61a3"


def flags(layer):
    ids = bytes.fromhex(layer["ids"])
    bits = int.from_bytes(bytes.fromhex(layer["tiled"]), "little")
    return ids, bytes((bits >> x) & 1 for x in ids)


def labels(raw):
    need(sha(raw) == memory.PINS["reader.json"], "different training data")
    rows = {tuple(x["key"]): x["streams"][0] for x in json.loads(raw)}

    def measured(i, j):
        def parts(arm, b):
            r = rows["mixed", i, j, arm, 0]
            return tuple(
                b"".join(v)
                for v in zip(
                    *(flags(c["trace"]["layers"][b]) for c in r["calls"]), strict=True
                )
            )

        result = []
        for b in range(3):
            ids, left = parts("serial", b)
            other, right = parts("chunk", b)
            need(ids == other and len(ids) == 440, "unpaired ranks")
            result.extend(x != y for x, y in zip(left, right, strict=True))
        return result

    groups = [measured(i, 0) for i in range(2)]
    need(
        all(row == measured(i, 1) for i, row in enumerate(groups)),
        "training partner drift",
    )
    return groups


def estimate(rule, groups):
    need(rule in RULES and groups, "empty or unknown partition")

    def key(point):
        return tuple(point[k] for k in RULES[rule])

    bins = {}
    for group in groups:
        for index, y in zip(POINTS, group, strict=True):
            need(type(y) is bool, "nonbinary change")
            counts = bins.setdefault(key(index), [1, 2])
            counts[0] += int(y)
            counts[1] += 1
    return [Fraction(*bins[key(x)]) for x in POINTS]


def brier(probs, group):
    need(len(probs) == len(group) == len(POINTS), "incomplete score")
    return sum((p - int(y)) ** 2 for p, y in zip(probs, group, strict=True)) / len(
        group
    )


def fit(groups):
    need(len(groups) == 2, "wrong training unit")
    folds = {
        k: [brier(estimate(k, [groups[1 - i]]), groups[i]) for i in (0, 1)]
        for k in RULES
    }
    eligible = [
        k
        for k in RULES
        if all(x < y for x, y in zip(folds[k], folds["pooled"], strict=True))
    ]
    rule = min(eligible, key=lambda k: max(folds[k]), default="pooled")
    counts = [sum(sum(g[b * 440 : (b + 1) * 440]) for g in groups) for b in range(3)]
    layer = counts.index(max(counts))
    return {
        "rule": rule,
        "folds": {k: list(map(str, v)) for k, v in folds.items()},
        "switches": counts,
        "queries": {
            "dream": [7 ^ (1 << layer), 0],
            "grid": [0, 1],
            "coordinate": [6, 4],
        },
        "unit": "unique_prompt",
        "train": 2,
        "nominal_ranks": len(POINTS),
        "labels": [bytes(x).hex() for x in groups],
    }


def predict(lesson, evidence, raw):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["evidence"] == sha(encode(evidence))
        and lesson["next"]["target"] == "isolate_full_prompt_segmentation"
        and lesson["next"]["max_plans"] == 1
        and not lesson["next"]["execute"]
        and not lesson["next"]["allow_payment"],
        "unapproved segmentation proposal",
    )
    return fit(labels(raw))
