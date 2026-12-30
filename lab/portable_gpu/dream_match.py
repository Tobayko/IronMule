"""Generate one prefill-only intervention per observed admission pattern."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_stream_lesson as prior

p = prior.p
need = p.need
PARENT = "b52ec5d383f7c5b40a0487ae5774002b69b38e463001a7476377624166a34ec5"
ORDERS = ("ABX", "BXA", "XAB", "AXB", "XBA", "BAX")


def estimate(panels, seed, kind):
    # Source only from full V80 calls of the OTHER seed. No use of
    # intervention observations. Both seeds are from the same CPU.
    (other,) = [s for s in p.http.SEEDS if s != seed]
    rows = [
        v["full"]
        for v in panels
        if v["seed"] == other and v["case"].startswith("copy") == (kind == "split")
    ]
    need(
        len(rows) == 2 and all(r["admitted_together"] for r in rows), "forecast support"
    )
    if kind == "split":
        # Equal work is a hypothesis, not a measured cost of two singles.
        times = []
        for r in rows:
            a, b = r["jobs"].values()
            need(
                a["paired"] and b["paired"] and a["prefill_ns"] == b["prefill_ns"],
                "joint source",
            )
            start, end = a["prefill_ns"]
            times.append(end - start)
        first = [-median(times) / 2, 0]
    else:
        need(kind == "invert", "intervention")
        costs = {26: [], 55: []}
        for r in rows:
            for j in r["jobs"].values():
                start, end = j["prefill_ns"]
                costs[j["prompt"]].append(end - start)
        first = [-median(costs[55]), median(costs[26])]
    return {"source_seed": other, "first_ns_by_slot": first, "end_ns_by_slot": [0, 0]}


def source(cell, waves):
    same = [
        w
        for w in waves
        if w["seed"] == cell["seed"]
        and w["case"] == cell["case"]
        and encode(prior.stratum(w)) == encode(cell["admission"])
    ]
    need(same and [w["arm"] for w in same] == cell["arms"], "missing admission")
    distinct = {encode(prior.study.review.signature(w)) for w in same}
    need(len(distinct) == 1, "nondeterministic reference")
    return same[0]


def proposal(lesson, report, waves):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["before_first_native"]
        and lesson["proposal"]["target"] == "matched_worker_admission"
        and lesson["proposal"]["limit"] == 1,
        "previous worker evidence",
    )
    need(
        lesson["admission_cells"] == prior.split(waves)
        and lesson["proposal"]["pairs"] == 14,
        "observed admission support",
    )
    cases = []
    visits = Counter()
    for cell in lesson["admission_cells"]:
        w = source(cell, waves)
        first = w["route"][0][2]
        lengths = [w["clients"][k]["prompt"] for k in first]
        if lengths == [149, 149]:
            need(lesson["joint_copies"] == 16, "missing rectangle")
            kind = "split"
        else:
            need(
                lengths == [55]
                and lesson["long_processed_first"] == 16
                and lesson["peer_share"][0] > 0.5,
                "no observed inversion",
            )
            kind = "invert"
        # Over a six-case cycle each arm has each position twice.
        sequence = ORDERS[visits[kind] % 6]
        visits[kind] += 1
        cases.append(
            {
                **cell,
                "type": kind,
                "order": sequence,
                "expected": sha(encode(prior.study.review.signature(w))),
                "forecast": estimate(report["panels"], w["seed"], kind),
            }
        )
    need(visits == {"split": 6, "invert": 8}, "family coverage")
    return {
        "parent": PARENT,
        "cells": cases,
        "max_waves": 42,
        "max_wave_ns": 60_000_000_000,
        "allow_http": False,
        "new_gpu": False,
        "change_service": False,
        **p.plan.DENY,
    }


def design(db):
    last = p.plan.record(db, "stream_lesson")
    need(last and len(last["dependencies"]) == 2, "no admission evidence")
    report = prior.study.replay()
    raw = prior.study.read("http")
    need(last["payload"] == prior.analyze(report, raw), "regraded lesson")
    return last["id"], proposal(last["payload"], report, raw["waves"])


def slots(w):
    return [k for k, j in sorted(w["jobs"].items(), key=lambda kv: kv[1]["slot"])]


def expected(cell, arm, w, ids):
    """Predict every native input and output digest before observing treatment."""
    need(
        arm in ("A", "B", "X")
        and cell["expected"] == sha(encode(prior.study.review.signature(w))),
        "wrong reference route",
    )
    base = w["route"]
    if arm != "B":
        return base
    keys = slots(w)
    if cell["type"] == "invert":
        need(
            [r[2] for r in base[:2]] == [[keys[1]], [keys[0]]],
            "unexpected original order",
        )
        return [base[1], base[0], *base[2:]]
    need(cell["type"] == "split" and base[0][2] == keys, "missing joint")
    separate = []
    for slot, k in enumerate(keys):
        rows = [[v, i, slot, i == len(ids[k]) - 1] for i, v in enumerate(ids[k])]
        separate.append([0, sha(encode(rows)), [k], [base[0][3][slot]]])
    return separate + base[1:]


def groups(original, kind, arm, seen):
    """The first singleton waits in the engine's final call, so yield it last."""

    def partition(fresh):
        result = list(original(fresh))
        layout = [
            [(s, len(job.ids), keep) for s, job, keep in group] for group in result
        ]
        target = (
            [[(0, 26, 0)], [(1, 55, 0)]]
            if kind == "invert"
            else [[(0, 149, 0), (1, 149, 0)]]
        )
        need(
            not seen
            and layout == target
            and arm in ("A", "B", "X")
            and kind in ("invert", "split"),
            "unexpected fresh group",
        )
        seen.append(layout)
        if arm != "B":
            yield from result
        else:
            # The engine reserves the first yielded singleton. Sequence
            # IDs have already been claimed. Never permute the fresh list.
            yield [fresh[1]]
            yield [fresh[0]]

    return partition
