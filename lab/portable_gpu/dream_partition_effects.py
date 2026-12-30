"""Prespecified paired contrasts on a cold CPU excerpt. No speed score."""

from math import fsum, sqrt

from . import dream_partition_check as gate
from .dream_match import need

same = gate.same
RIVALS = (13845, 235013)
ORDERS = ("A", "B", "AA", "B", "A", "AA")


def compare(x, y):
    """Report differences in float64, including a fixed signed decision margin."""
    import numpy as np

    diff = y.astype("<f8") - x.astype("<f8")
    signs = diff[RIVALS[1]] - diff[RIVALS[0]]
    return {
        "unequal_bits": int(np.count_nonzero(x.view("<u4") != y.view("<u4"))),
        "unequal_values": int(np.count_nonzero(diff)),
        "l2": sqrt(fsum(float(v) for v in diff * diff)),
        "max_abs": float(np.abs(diff).max()),
        "rival_margin_shift": float(signs),
    }


def changed(left, right, key):
    a = left["answers"][key]
    b = right["answers"][key]
    return [
        [j, t]
        for j, (r, s) in enumerate(zip(a, b, strict=True))
        for t, (x, y) in enumerate(zip(r, s, strict=True))
        if x != y
    ]


def compare_rows(rows, buf, label, left, right):
    x, y = rows[left], rows[right]
    a, b = x["spec"], y["spec"]
    same([x["case"], a["order"], a["target"]], [y["case"], b["order"], b["target"]])
    if label == "partition":
        same(a["decode"], b["decode"])
        # Changes from two adjacent singleton calls to one joint call.
        pair = b["pair"]
        i = b["prefill"].index(pair)
        same(
            a["prefill"],
            b["prefill"][:i] + [[pair[0]], [pair[1]]] + b["prefill"][i + 1 :],
        )
    elif label == "decode":
        same(a["prefill"], b["prefill"])
        same(a["decode"][0], [s for group in b["decode"] for s in group])
        need(len(a["decode"]) == 1 and len(b["decode"]) == 2, "no decode intervention")
        # No later decode can have affected already collected first logits.
        for u, v in zip(x["answers"]["logits"], y["answers"]["logits"], strict=True):
            same(u[0], v[0])
    else:
        need(label == "preparation" and x["case"] == 9, "unexpected contrast")
        same(a["decode"], b["decode"])
    metrics = [
        compare(buf[u], buf[v]) for u, v in zip(x["vectors"], y["vectors"], strict=True)
    ]
    return {
        "factor": label,
        "case": x["case"],
        "left": left,
        "right": right,
        "focus": [x["focus"], y["focus"]],
        "vectors": metrics,
        "changed_logits": changed(x, y, "logits"),
        "changed_tokens": changed(x, y, "tokens"),
    }


def _equivalent(rows, indices):
    first = rows[indices[0]]
    for i in indices[1:]:
        second = rows[i]
        for k in ("answers", "vectors", "ranked", "focus", "case", "original"):
            same(first[k], second[k])
        for k in ("order", "prefill", "decode", "pair", "target"):
            same(first["spec"][k], second["spec"][k])


def formation(rows):
    need(len(rows) == 40, "unfinished diagnostic")
    same([(row["case"], row["spec"]) for row in rows], gate.oracle.planned())
    cells = {}
    for i in (0, 6, 15, 21, 28, 34):
        block = rows[i : i + 6]
        same([v["spec"]["role"] for v in block], ORDERS)
        _equivalent(rows, [i, i + 2, i + 4, i + 5])
        _equivalent(rows, [i + 1, i + 3])
        for j in (i, i + 1):
            spec = rows[j]["spec"]
            key = (
                rows[j]["case"],
                len(spec["decode"]) == 2,
                spec["pair"] in spec["prefill"],
            )
            need(key not in cells, "duplicate contrast")
            cells[key] = j
    _equivalent(rows, [12, 14, 27])
    need(len(cells) == 12, "missing blocks")
    return cells


def attribution(rows, cells):
    """Assert a cause only for the changed token at both levels and layouts."""
    prep = all(
        rows[base]["focus"] == rows[cells[9, split, False]]["focus"]
        for base, split in ((12, True), (13, False))
    )
    early = all(r["focus"][0] == 235013 for r in rows[:28])
    pairs = early and prep
    decode = early and prep
    for case in (7, 9):
        for split in (False, True):
            for joint in (False, True):
                t = rows[cells[case, split, joint]]["focus"][1]
                pairs &= t == RIVALS[int(not joint)]
                decode &= t == RIVALS[int(split)]
    need(not (pairs and decode), "ambiguous cause")
    return {
        "local_cause": "prefill_pairing"
        if pairs
        else "decode_partition"
        if decode
        else "unresolved",
        "stable_focal_first": early,
        "preparation_preserves_tokens": prep,
        "proof": "intervention" if pairs or decode else "observation",
        "within": "target_second_greedy_token_on_one_cpu_excerpt",
        "lower_level_mechanism": "unresolved",
        "independent_hardware": False,
    }


def analyze(raw):
    rows, buf, stop = gate.run(raw)
    cells = formation(rows)
    effects = []
    for case in (7, 9, 11, 14):
        for split in (False, True) if case in (7, 9) else (False,):
            effects.append(
                compare_rows(
                    rows,
                    buf,
                    "partition",
                    cells[case, split, False],
                    cells[case, split, True],
                )
            )
    for case in (7, 9):
        for paired in (False, True):
            effects.append(
                compare_rows(
                    rows,
                    buf,
                    "decode",
                    cells[case, False, paired],
                    cells[case, True, paired],
                )
            )
    effects.append(compare_rows(rows, buf, "decode", 13, 12))
    for base, split in ((12, True), (13, False)):
        effects.append(
            compare_rows(rows, buf, "preparation", base, cells[9, split, False])
        )
    metrics = {
        "processes": len(rows),
        "wave_anchors": sum(u["original"] for u in rows),
        "calls": sum(u["calls"] for u in rows),
        "unique_vectors": len(buf),
        "paths": sum(len(u["answers"]["tokens"]) for u in rows),
        "elapsed_ns": sum(u["elapsed_ns"] for u in rows),
        "end_ns": stop,
        "max_rss_kib": max(u["rss_kib"] for u in rows),
    }
    terms = [
        {
            "case": c,
            "split": s,
            "joint": p,
            "row": i,
            "answer": rows[i]["focus"],
            "ranked": rows[i]["ranked"],
            "digests": rows[i]["vectors"],
        }
        for (c, s, p), i in cells.items()
    ]
    return {
        "scope": gate.SCOPE,
        "protocol": gate.PROTOCOL,
        "observations": metrics,
        "cells": terms,
        "effects": effects,
        "result": attribution(rows, cells),
        "rights": gate.oracle.DENY,
        "next": "guard_and_investigate",
        "usd": 0,
    }, rows
