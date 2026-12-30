"""Audit matched worker ablations and score predictions against each control."""

from itertools import pairwise
from statistics import mean, median

from ironmule._experience_store import encode

from . import dream_match_collect as collect
from . import dream_stream_review as trace

p, plan, need = collect.p, collect.plan, collect.need
ordered = trace.original.ordered
CLOCKS = ("visible", "terminal", "first", "finished")


def examine(w, cell, arm, old, tasks, ids, refs):
    collect.bind(w, cell, arm, old, tasks, ids, refs)
    keys = plan.slots(w)
    expected = (
        [[[0, 26, 0]], [[1, 55, 0]]]
        if cell["type"] == "invert"
        else [[[0, 149, 0], [1, 149, 0]]]
    )
    need(
        w["full"] is True
        and encode(w["layout"]) == encode(expected)
        and [j["slot"] for j in map(w["jobs"].get, keys)] == [0, 1]
        and w["take_ns"].keys() == w["text"].keys() == ids.keys()
        and 0 < w["elapsed"] <= 60_000_000_000,
        "layout or deadline",
    )
    stats = trace.original.verify_counts(w, ids)
    first = trace.route(w, ids)
    calls = w["calls"]
    need(
        encode([[b, h, m, t] for b, _, _, h, m, t in calls]) == encode(w["route"])
        and stats["mixed_ns"] == 0
        and stats["shared_decode"] > 0,
        "unmatched native work",
    )
    last = 1
    for b, n, start, end in w["polls"]:
        need(
            type(b) is type(n) is int
            and b == 0
            and 0 <= n <= len(calls)
            and ordered(
                max(last, calls[n - 1][2] if n else 1),
                start,
                end,
                calls[n][1] if n < len(calls) else w["elapsed"],
            ),
            "poll clock",
        )
        last = end
    jobs = []
    for k in keys:
        j = w["jobs"][k]
        take = w["take_ns"][k]
        if w["kinds"][k] == "join":
            _, n, a, b = w["polls"][0]
            need(n == 0 and ordered(a, j["dispatch"], b, take), "join clock")
        else:
            need(ordered(take, w["polls"][0][2]), "initial clock")
        ticks = [t for t, _ in j["worker"]]
        need(
            ordered(j["dispatch"], take, j["admit"], w["signal"], calls[0][1])
            and ordered(*ticks, j["terminal"], w["elapsed"])
            and all(a < b for a, b in pairwise(ticks))
            and all(a <= b for a, b in zip(j["ticks"], ticks, strict=True)),
            "worker clock",
        )
        text = w["text"][k]
        need(
            all(type(v) is str for v in text) and text[-1] == "" and any(text),
            "empty stream",
        )
        visible = next(t for t, s in zip(ticks, text, strict=True) if s)
        jobs.append(
            {
                "prompt": len(ids[k]),
                "visible": visible,
                "native_end": calls[first[k]][2],
                **{field: j[field] for field in CLOCKS[1:]},
            }
        )
    tokens = sum(len(j["tokens"]) - 1 for j in w["jobs"].values())
    end = max(j["terminal"] for j in jobs)
    return {
        "jobs": jobs,
        "tokens": tokens,
        "last_ns": end,
        "visible_tps": tokens * 1e9 / end,
        "elapsed_ns": w["elapsed"],
        "native": stats,
    }


def compare(candidate, control):
    need(candidate["tokens"] == control["tokens"] > 0, "throughput numerator")
    costs = [
        {k: b[k] - a[k] for k in (*CLOCKS, "native_end")}
        for b, a in zip(candidate["jobs"], control["jobs"], strict=True)
    ]
    losses = [f"{slot}.{k}" for slot, c in enumerate(costs) for k in CLOCKS if c[k] > 0]
    if candidate["last_ns"] >= control["last_ns"]:
        losses.append("throughput")
    return {
        "delta_ns": costs,
        "vetoes": losses,
        "tps_ratio": control["last_ns"] / candidate["last_ns"],
        "stage_ns": {
            k: candidate["native"][k] - control["native"][k]
            for k in ("prefill_ns", "decode_ns")
        },
    }


def errors(rows, slot):
    # Shared control pairs are correlated. Never use these as independent trials.
    pairs = [
        (r["forecast"]["first_ns_by_slot"][slot], c["delta_ns"][slot])
        for r in rows
        for c in r["against"].values()
    ]
    return {
        "forecast_mae_ns": mean(abs(pred - d["visible"]) for pred, d in pairs),
        "zero_mae_ns": mean(abs(d["visible"]) for _, d in pairs),
        "finish_zero_mae_ns": mean(abs(d["terminal"]) for _, d in pairs),
        "finish_carry_mae_ns": mean(abs(d["terminal"] - pred) for pred, d in pairs),
        "worker_minus_native_abs_ns": mean(
            abs(d["visible"] - d["native_end"]) for _, d in pairs
        ),
        "median_first_ns": median(d["visible"] for _, d in pairs),
        "median_finish_ns": median(d["terminal"] for _, d in pairs),
        "earlier_than_both": sum(
            all(c["delta_ns"][slot]["visible"] < 0 for c in r["against"].values())
            for r in rows
        ),
        "later_than_both": sum(
            all(c["delta_ns"][slot]["visible"] > 0 for c in r["against"].values())
            for r in rows
        ),
    }


def summarize(rows):
    by_seed = {
        str(seed): [errors([r for r in rows if r["seed"] == seed], s) for s in range(2)]
        for seed in p.http.SEEDS
    }

    def wins(k1, k2):
        return [
            all(rep[s][k1] < rep[s][k2] for rep in by_seed.values()) for s in range(2)
        ]

    passed = [sum(not c["vetoes"] for c in r["against"].values()) for r in rows]
    return {
        "cells": len(rows),
        "both": passed.count(2),
        "one": passed.count(1),
        "neither": passed.count(0),
        "all_cells": all(v == 2 for v in passed),
        "slots": [errors(rows, s) for s in range(2)],
        "by_seed": by_seed,
        "first_beats_zero_both_seeds": wins("forecast_mae_ns", "zero_mae_ns"),
        "finish_zero_beats_carry_both_seeds": wins(
            "finish_zero_mae_ns", "finish_carry_mae_ns"
        ),
        "minimum_tps_ratio": min(
            c["tps_ratio"] for r in rows for c in r["against"].values()
        ),
        "both_faster_tps": sum(
            all(c["tps_ratio"] > 1 for c in r["against"].values()) for r in rows
        ),
    }
