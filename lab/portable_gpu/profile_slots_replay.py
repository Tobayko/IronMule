"""Recompute the isolated slot experiment from separate diagnostic and timed runs.

CPU observations are never eligible for the generation journal. No HTTP or device claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import generation_bundle, paired_35b, paired_watch, profile_slots
from .pair_first_worker import CPU_LIBS, MODEL
from .profile_slots import require


def _same(x, y, field):
    require(encode(x) == encode(y), field)


def _ns(n):
    require(type(n) is int and 0 < n <= 3600 * 10**9, "timer")
    return n


def _geometry(active):
    # Consecutive IDs have constant (slot - rank).
    return [[slot for _, slot in run] for _, run in groupby(enumerate(active), lambda x: x[1] - x[0])]


def _timings(arm, requests):
    elapsed, decode = _ns(arm["elapsed_ns"]), _ns(arm["decode_ns"])
    require(decode < elapsed, "decode duration")
    rows = []
    for r, first, last in zip(requests, arm["first_ns"], arm["finished_ns"], strict=True):
        require(_ns(first) <= _ns(last) <= elapsed, "request time")
        rows.append({"prompt_tokens": r["length"], "completion_tokens": len(r["tokens"]),
                     "ttft_ms": first / 1e6, "latency_ms": last / 1e6, "correct": r["correct"]})
    first, last = arm["first_ns"], arm["finished_ns"]
    delivery = [i for call in arm["prefill"] for i in call]
    _same([first[i] for i in delivery], sorted(first), "first-token order")
    require(max(first) + decode <= max(last), "overlapping prefill and decode clocks")
    # These waves have neither joins nor speculative tokens. Every step
    # visits the active streams in ascending slot order.
    emitted = sorted((len(r["tokens"]), r["slot"], last[i]) for i, r in enumerate(requests)
                     if len(r["tokens"]) > 1)
    times = [stamp for _, _, stamp in emitted]
    require(times and min(times) > max(first) and times == sorted(times), "completion order")
    metrics = paired_35b._metrics([{"requests": rows, "elapsed_s": elapsed / 1e9}])
    return {**metrics, "decode_ms": decode / 1e6, "elapsed_ms": elapsed / 1e6}


def _verify_arm(tok, tasks, ids, expected, raw, timed):
    lengths = list(map(len, ids))
    queue = sorted(range(16), key=lengths.__getitem__)
    by_slot = dict(zip(expected, queue, strict=True))
    _same(raw["requests"], timed["requests"], "diagnostic and timed tokens or placement")
    _same(raw["prefill"], timed["prefill"], "prefill calls")
    _same(raw["counters"], timed["counters"], "prefill counters")
    pairs = [n for n, count in Counter(lengths).items() for _ in range(count // 2)]
    _same(raw["counters"], [len(pairs), len(pairs) * 2, sum(pairs) * 2], "expected pairs")
    # Standard cold path emits all the paired rectangles first. The first
    # singleton's rows wait for the main batch, behind the other singles.
    rectangles, singles = [], []
    for _, members in groupby(queue, key=lengths.__getitem__):
        indexes = list(members)
        rectangles.extend([indexes[i:i + 2] for i in range(0, len(indexes) - 1, 2)])
        if len(indexes) % 2:
            singles.append([indexes[-1]])
    _same(raw["prefill"], rectangles + singles[1:] + singles[:1], "prefill calls and order")
    require(raw.keys() == {"requests", "steps", "prefill", "counters"}
            and timed.keys() == raw.keys() | {"first_ns", "finished_ns", "decode_ns", "elapsed_ns"},
            "mixing timing and diagnostics")
    requests = raw["requests"]
    for i, (row, task, prompt) in enumerate(zip(requests, tasks, ids, strict=True)):
        tokens = row["tokens"]
        require(type(tokens) is list and 0 < len(tokens) <= task.limit
                and all(type(t) is int and 0 <= t < tok.n_vocab for t in tokens)
                and tokens[-1] in tok.eos_token_ids and not set(tokens[:-1]).intersection(tok.eos_token_ids),
                "output tokens")
        answer = tok.decode(tokens[:-1])
        _same(row, {"slot": expected[queue.index(i)], "prompt": sha(encode(prompt)), "length": len(prompt),
                    "tokens": tokens, "answer": sha(answer.encode()), "correct": task.grade(answer), "stop": "eos"},
              "independent grading or routing")
    step_count = max(len(row["tokens"]) for row in requests) - 1
    splits = 0
    for k, diagnosis, clock in zip(range(1, step_count + 1), raw["steps"], timed["steps"], strict=True):
        active = sorted(slot for slot, i in by_slot.items() if len(requests[i]["tokens"]) > k)
        groups = _geometry(active)
        _same(diagnosis, {"slots": active, "native": groups}, "native dispatch")
        _same(clock, {"slots": active, "native": None}, "timed dispatch")
        splits += len(groups)
    return {"groups": splits, "steps": step_count, "correct": sum(r["correct"] for r in requests),
            **_timings(timed, requests)}


def _metadata(record, diagnostic, source, samples, plan, native):
    require(native.keys() == CPU_LIBS, "non-CPU backend")
    _same({k: v for k, v in record.items() if k != "periods"},
          {"training": source, "controls": sha(encode(samples)), "model": MODEL, "native": native,
           "length": plan.length, "right": plan.right, "diagnostic": diagnostic,
           "gpu_runs": 0, "g2": False, "serving_authorized": False}, "assignment or runtime")


def review(tok, source, samples, diagnostic, timing, native):
    plan = profile_slots.learn(samples)
    require(plan is not None, "no trained move")
    _metadata(diagnostic, True, source, samples, plan, native)
    _metadata(timing, False, source, samples, plan, native)
    evidence = []
    prior = {}
    schedule = [(s, order) for s in paired_35b.SEEDS for order in paired_watch.ORDERS]
    for (seed, order), trace, observed in zip(schedule, diagnostic["periods"], timing["periods"], strict=True):
        tasks = paired_35b._workload(seed)[1][0]
        ids = [list(tok.apply_chat_template([{"role": "user", "content": t.prompt}], add_generation_prompt=True,
                                            tokenize=True, enable_thinking=False)) for t in tasks]
        require(len(ids) == len({tuple(seq) for seq in ids}) == 16, "first wave")
        move = plan.assign(sorted(map(len, ids)))
        require(move != tuple(range(16)), "inactive move")
        for period in (trace, observed):
            require(period.keys() == {"seed", "order", "arms"}, "period fields")
            _same([period["seed"], period["order"], sorted(period["arms"])],
                  [seed, list(order), sorted(order)], "period")
        metrics = {}
        for arm in order:
            slots = move if arm == "B" else tuple(range(16))
            raw = trace["arms"][arm]
            metrics[arm] = _verify_arm(tok, tasks, ids, slots, raw, observed["arms"][arm])
            invariant = [raw["prefill"], [r["tokens"] for r in raw["requests"]]]
            _same(invariant, prior.setdefault(seed, invariant), "matched sequences and first calls")
        b = metrics["B"]
        # Diagnostic only. Do not select the better order, average a loss
        # away or let an incorrect control count as a qualification.
        misses = [key for key in paired_35b.HIGHER if b[key] < max(metrics[k][key] for k in ("A", "AA"))]
        misses += [key for key in paired_35b.LOWER if b[key] > min(metrics[k][key] for k in ("A", "AA"))]
        if any(m["correct"] != 16 for m in metrics.values()):
            misses.append("accuracy")
        evidence.append({"seed": seed, "order": list(order), "arms": metrics, "misses": misses})
    differences = [row["arms"]["B"]["decode_ms"] - min(row["arms"][k]["decode_ms"] for k in ("A", "AA"))
                   for row in evidence]
    return {"periods": evidence, "decode_delta_ms_median": median(differences),
            "decode_faster_than_both": sum(d < 0 for d in differences), "g2": False,
            "serving_authorized": False, "gpu_runs": 0, "training": source}


def _read(path):
    return json.loads(generation_bundle._read(path, 1 << 20), object_pairs_hook=paired_watch._unique_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "diagnostic", "timing"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0",
            "local CPU replay")
    from ironmule import ggml_binary
    from ironmule.gguf_tokenizer import GgufTokenizer

    with args.model.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == MODEL, "GGUF")
    source, samples = profile_slots.controls(args.archive)
    with closing(GgufTokenizer(str(args.model))) as tok:
        report = review(tok, source, samples, _read(args.diagnostic), _read(args.timing),
                        ggml_binary.identity()["sha256"])
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
