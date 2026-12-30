"""Reconstruct the native queue intervention from full, pinned CPU records.

Every control and every failed row stays in the denominators. A positive
finding can only nominate a hypothesis. This module has no serving path.
"""

from __future__ import annotations

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_take as design
from . import pair_first_worker as probe
from . import paired_35b, training_history

WIDTHS = (0, 1000, 2000, 4000, None)
SEEDS = (44021, 44117)
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
FILES = tuple(f"{s}-{o[0]}.json" for s in SEEDS for o in ORDERS)
FIELDS = {
    "arm",
    "split",
    "release",
    "lengths",
    "prompts",
    "outputs",
    "trace",
    "counts",
    "route",
    "elapsed_ns",
    "delay_us",
    "first_ns",
    "done_ns",
    "tokens",
}


def need(ok, why):
    if not ok:
        raise ValueError(f"invalid CPU counterexperiment ({why})")


def _timing(row, arm, delay):
    times = row["elapsed_ns"]
    first, done = row["first_ns"], row["done_ns"]
    pair = delay is not None
    retry = "retry" in times
    keys = {"empty", "returned"}
    if pair:
        keys.update(("inserted", "removed", "rendered", "ready"))
    if retry:
        keys.add("retry")
    need(
        type(times) is dict
        and times.keys() == keys
        and type(first) is type(done) is list
        and len(first) == len(done) == 1 + pair
        and all(
            type(t) is int and 0 < t < 10**12 for t in [*times.values(), *first, *done]
        ),
        "clock fields",
    )
    t, leave = times["empty"], times["returned"]
    need(
        t <= leave <= min(first)
        and all(f <= d for f, d in zip(first, done, strict=True)),
        "terminal clocks",
    )
    origins = [0]
    if pair:
        inserted = times["inserted"]
        origins.append(inserted)
        need(
            t + delay * 1000
            <= inserted
            <= times["removed"]
            <= times["rendered"]
            <= times["ready"]
            <= first[1]
            and first[0] <= first[1]
            and times["ready"] <= done[0],
            "worker chronology",
        )
        if not retry:
            need(first[0] <= times["removed"], "unreported retry")
    if retry:
        need(
            pair
            and arm == "B"
            and times["inserted"] <= times["retry"] <= times["removed"]
            and times["retry"] < t + 2_000_000
            and times["ready"] <= leave,
            "out-of-window retry",
        )
    return {
        "retry": retry,
        "clock_sha256": sha(encode([times, first, done])),
        "member_ttft_ns": [f - a for f, a in zip(first, origins, strict=True)],
        "wait_ns": leave - t,
        "overrun": retry and leave - t >= 2_000_000,
        "tokenization_complete_ns": times["rendered"] - t if pair else None,
        "ready_ns": times["ready"] - t if pair else None,
        "inserted_ns": times["inserted"] - t if pair else None,
        "ttft_ns": max(f - a for f, a in zip(first, origins, strict=True)),
        "latency_ns": max(d - a for d, a in zip(done, origins, strict=True)),
        "tps": sum(map(len, row["tokens"])) * 1e9 / max(done),
    }


def _native(row, pair, timing):
    keys = row["trace"]
    grouped = row["counts"].get("calls") == 1
    expected = [{"kind": "first", "item": 0}]
    if pair:
        join = {"kind": "join", "width": 1, "retired": []}
        if timing["retry"]:
            expected.insert(0, join)
        else:
            expected.append(join)
        if grouped:
            need(timing["retry"], "unearned grouping")
            expected.insert(
                1, {"kind": "pair", "items": [0, 1], "slots": [0, 1], "rows": 298}
            )
        expected.append({"kind": "first", "item": 1})
    delta = {"calls": int(grouped), "prompts": 2 * grouped, "rows": 298 * grouped}
    need(
        (pair or not grouped)
        and encode(expected) == encode(keys)
        and encode(row["counts"]) == encode(delta),
        "native trace or counters",
    )
    return grouped


def _answers(row, tokenizer, tasks):
    prompts, outputs, correct = [], [], []
    for task, ids in zip(tasks, row["tokens"], strict=True):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": task.prompt}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
        need(len(tokens) == 149, "prompt size")
        prompts.append(sha(encode(tokens)))
        stops = set(tokenizer.eos_token_ids)
        need(
            type(ids) is list
            and 2 <= len(ids) <= task.limit
            and all(type(i) is int and 0 <= i < tokenizer.n_vocab for i in ids)
            and not stops.intersection(ids[:-1]),
            "token sequence",
        )
        stopped = ids[-1] in stops
        need(stopped or len(ids) == task.limit, "truncation")
        answer = tokenizer.decode(ids[:-1] if stopped else ids)
        outputs.append(sha(encode([ids, "stop" if stopped else "length", answer])))
        correct.append(bool(stopped and task.grade(answer)))
    need(
        prompts == row["prompts"] and outputs == row["outputs"],
        "prompt or decoded answer",
    )
    return correct


def inspect_row(row, arm, delay, tokenizer, tasks):
    need(
        row.keys() == FIELDS
        and row["arm"] == arm
        and encode(row["delay_us"]) == encode(delay)
        and encode(row["split"]) == b"1"
        and row["release"] == "external"
        and row["route"] is None
        and encode(row["lengths"]) == encode([149] * len(tasks)),
        "cell",
    )
    timing = _timing(row, arm, delay)
    return {
        **timing,
        "grouped": _native(row, delay is not None, timing),
        "correct": _answers(row, tokenizer, tasks),
        "outputs": row["outputs"],
    }


def contrast(seed, order, delay, arms):
    a, b, aa = (arms[k] for k in ("A", "B", "AA"))
    losses = [
        field
        for field in ("ttft_ns", "latency_ns")
        if b[field] > min(a[field], aa[field])
    ]
    if b["tps"] < max(a["tps"], aa["tps"]):
        losses.append("throughput")
    if b["overrun"]:
        losses.append("retry_overrun")
    if not all(all(x["correct"]) for x in arms.values()):
        losses.append("accuracy")
    if a["outputs"] != b["outputs"] or aa["outputs"] != b["outputs"]:
        losses.append("changed_answer")
    restored = b["grouped"] and not a["grouped"] and not aa["grouped"]
    improved = all(b[f] < min(a[f], aa[f]) for f in ("ttft_ns", "latency_ns"))
    return {
        "seed": seed,
        "order": list(order),
        "delay_us": delay,
        "arms": arms,
        "losses": losses,
        "restored": restored,
        "both_tails_faster": improved,
    }


def check_block(raw, seed, order, tokenizer, native):
    need(type(raw) is bytes and 0 < len(raw) < 1 << 20, "receipt size")
    record = training_history._json(raw)
    expected = dict(
        model=probe.MODEL, native=native, seed=seed, order=list(order), **design.DENY
    )
    need(
        raw == encode(record) + b"\n"
        and encode({k: v for k, v in record.items() if k != "rows"}) == encode(expected)
        and len(record["rows"]) == 15,
        "receipt header",
    )
    copy = paired_35b._workload(seed)[0][13 if seed == 44021 else 0]
    result = []
    for i, delay in enumerate(WIDTHS):
        tasks = copy[:1] if delay is None else copy
        arms = {
            arm: inspect_row(record["rows"][3 * i + j], arm, delay, tokenizer, tasks)
            for j, arm in enumerate(order)
        }
        result.append(contrast(seed, order, delay, arms))
    return result


def summarize(blocks):
    need(
        [(r["seed"], r["order"], r["delay_us"]) for r in blocks]
        == [(s, list(o), d) for s in SEEDS for o in ORDERS for d in WIDTHS],
        "missing crossed control",
    )
    clocks = [x["clock_sha256"] for c in blocks for x in c["arms"].values()]
    need(len(clocks) == len(set(clocks)) == 60, "reused clocks")
    delays = []
    for delay in WIDTHS:
        cells = [c for c in blocks if c["delay_us"] == delay]
        restored = sum(c["restored"] for c in cells)
        waits = {a: median(c["arms"][a]["wait_ns"] for c in cells) for a in ORDERS[0]}
        delays.append(
            {
                "delay_us": delay,
                "recovered": restored,
                "first_member_slower_than_both": sum(
                    c["arms"]["B"]["member_ttft_ns"][0]
                    > max(c["arms"][a]["member_ttft_ns"][0] for a in ("A", "AA"))
                    for c in cells
                ),
                "slower_singleton": sum(
                    delay is None and bool(set(c["losses"]) & {"ttft_ns", "latency_ns"})
                    for c in cells
                ),
                "median_admission_ns": waits,
                "both_tails_faster": sum(c["both_tails_faster"] for c in cells),
                "loss_count": sum(bool(c["losses"]) for c in cells),
                "consistent": all(
                    c["restored"] and c["both_tails_faster"] for c in cells
                ),
            }
        )
    vetoes = {
        reason: sum(reason in c["losses"] for c in blocks)
        for reason in sorted({s for c in blocks for s in c["losses"]})
    }
    if not any(row["consistent"] for row in delays):
        vetoes["no_repeatable_delay"] = 1
    grades = {a: sum(sum(c["arms"][a]["correct"]) for c in blocks) for a in ORDERS[0]}
    return {
        "outcome": "reject" if vetoes else "further_study_only",
        "vetoes": vetoes,
        "delays": delays,
        "answers_per_arm": 36,
        "correct": grades,
        "cells": blocks,
        "remaining_sweeps": 0,
        **design.DENY,
    }


def review(receipts, tokenizer, native):
    need(
        set(receipts) == set(FILES)
        and native.keys() == probe.CPU_LIBS
        and all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in native.values()),
        "receipt set",
    )
    blocks = []
    for seed in SEEDS:
        for order in ORDERS:
            raw = receipts[f"{seed}-{order[0]}.json"]
            blocks.extend(check_block(raw, seed, order, tokenizer, native))
    return summarize(blocks)
