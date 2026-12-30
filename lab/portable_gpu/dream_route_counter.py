"""Prespecified single-thread address intervention. No extrapolation to CUDA."""

from statistics import median

import numpy as np

from ironmule._experience_store import sha

from . import dream_route_collect as collect
from .dream_match import need

PROTOCOL = "5fb96cd170a6eb9edd33c66dce6db90863983189fa20f1275ca8ba63a1b2ea73"
ORDERS = ("ORC", "OCR", "ROC", "RCO", "COR", "CRO")
STRIDE = 229712


def aliases(rows):
    a, b = rows
    need(
        len(a) == len(b) == 8
        and all(type(n) is int and n in range(256) for n in a + b)
        and all(len(set(u)) == 8 for u in rows),
        "invalid addresses",
    )
    free = iter(sorted(set(range(256)) - set(a + b)))
    replaced = [next(free) if e in a and a[i] != e else e for i, e in enumerate(b)]
    return [rows, [a, replaced], [[(e + 97) % 256 for e in r] for r in rows]]


def review(data, records):
    need(len(data) == 40 * STRIDE, "missing native output")
    results = []
    for frame, (seed, name, i) in enumerate(collect.keys("observe")):
        for il, row in enumerate(records[frame]["layers"]):
            at = (4 * frame + il) * STRIDE
            buf = data[at : at + STRIDE]
            offset = 0
            outputs = {}
            for key in ("gate", "up", "swiglu", "down"):
                n = 65536 if key == "down" else 16384
                parts = [buf[offset + j * n : offset + (j + 1) * n] for j in (0, 1)]
                need(
                    all(
                        np.isfinite(np.frombuffer(x, dtype="<f4")).all() for x in parts
                    ),
                    "nonfinite",
                )
                outputs[key] = [sha(x) for x in parts]
                offset += 2 * n
            ns = np.frombuffer(buf, dtype="<u8", count=18, offset=offset).reshape(6, 3)
            ids = np.frombuffer(buf, dtype="<i4", offset=offset + 144).reshape(3, 2, 8)
            results.append(
                {
                    "seed": seed,
                    "wave": name,
                    "step": i,
                    "block": il,
                    "outputs": outputs,
                    "ids": ids.tolist(),
                    "ns": ns.tolist(),
                }
            )
    return results


def describe(rows):
    need(rows, "empty address cell")
    return {
        "count": len(rows),
        "slower_than_both": sum(r["margin_ns"] > 0 for r in rows),
        "median_margin_ns": median(r["margin_ns"] for r in rows),
        "median_control_spread_ns": median(r["spread_ns"] for r in rows),
        "median_absolute_gap_ns": median(abs(r["margin_ns"]) for r in rows),
    }


def score(results, records):
    need(len(results) == 40 and len(records) == 10, "missing CPU frames")
    metrics = []
    wrong = []
    for j, item in enumerate(results):
        seed, wave, step = collect.keys("observe")[j // 4]
        need(
            [item[k] for k in ("seed", "wave", "step", "block")]
            == [seed, wave, step, j % 4],
            "wrong native frame",
        )
        ref = records[j // 4]["layers"][j % 4]
        maps = aliases(ref["ids"])
        need(item["ids"] == maps, "changed intersection")
        for key in ("gate", "up", "swiglu", "down"):
            if ref["stages"][key] != item["outputs"][key]:
                wrong.append([j, key])
        changed = sum(x != y for x, y in zip(maps[0][1], maps[1][1], strict=True))
        ns = item["ns"]
        need(
            len(ns) == 6
            and all(
                len(x) == 3
                and all(type(v) is int and 0 < v < 240_000_000_000 for v in x)
                for x in ns
            ),
            "unbalanced timing",
        )
        o, r, c = map(median, zip(*ns, strict=True))
        metrics.append(
            {
                "seed": seed,
                "wave": wave,
                "step": step,
                "block": j % 4,
                "changed": changed,
                "median_ns": [o, r, c],
                "vs_original_ns": r - o,
                "vs_relabel_ns": r - c,
                "margin_ns": r - max(o, c),
                "spread_ns": abs(o - c),
            }
        )
    if wrong:
        return {
            "eligible": False,
            "mismatches": wrong,
            "supported": False,
            "timing": None,
        }
    changed = [m for m in metrics if m["changed"]]
    null = describe([m for m in metrics if not m["changed"]])
    treatment = describe(changed)
    groups = []
    for s in collect.data.SEEDS:
        for name in collect.data.STEPS:
            members = [m for m in changed if m["seed"] == s and m["wave"] == name]
            groups.append(
                {
                    "seed": s,
                    "wave": name,
                    **(describe(members) if members else {"count": 0}),
                }
            )
    tests = {
        "all_cells": all(g["count"] and g["median_margin_ns"] > 0 for g in groups),
        "majority": 2 * treatment["slower_than_both"] > len(changed),
        "above_noise": treatment["median_margin_ns"]
        > max(treatment["median_control_spread_ns"], null["median_absolute_gap_ns"]),
    }
    return {
        "eligible": True,
        "mismatches": [],
        "supported": all(tests.values()),
        "tests": tests,
        "timing": {
            "changed": treatment,
            "null": null,
            "cells": groups,
            "frames": metrics,
        },
    }
