"""Fresh replication at family level after the single-shape hypothesis failed."""

import ctypes as C
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_inner105_profile as base
from .dream_match import need

CASES = ((10531, 47), (10537, 55), (10541, 63))
FAMILY = "MUL_MAT/q8_0"


def pair(tok, seed, length):
    ids = [
        base.prior.panel.strategy_probe._specimen(tok, seed, i)[:length] for i in (0, 1)
    ]
    need(ids[0] != ids[1] and [len(x) for x in ids] == [length] * 2, "fresh pair")
    return ids


def measure(binary):
    model, identity = base.setup(binary)
    impl = C.CDLL("/libexec/libggml-cpu.so.1")
    impl.im_begin.argtypes = []
    impl.im_begin.restype = None
    impl.im_end.argtypes = [C.POINTER(C.POINTER(base.Node))]
    impl.im_end.restype = C.c_int
    records = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        e.prefill_batch = True
        base.prior.old.check(e)
        for seed, length in CASES:
            ids = pair(tok, seed, length)
            records.append(profile_pair(e, ids, seed, length, impl))
    return {"identity": identity, "records": records, "diagnosis": decide(records)}


def profile_pair(e, ids, seed, length, impl):
    e._clear()
    jobs = [base.trace.gg.Job(x.copy(), 12) for x in ids]
    original = e._decode_batch
    calls = []
    graph = []

    def invoke(batch, outputs, **options):
        indices = list(outputs)
        prompt = not calls
        if prompt:
            need(
                batch.n_tokens == 2 * length
                and indices == [length - 1, 2 * length - 1]
                and all(
                    batch.token[i] == ids[i // length][i % length]
                    and batch.pos[i] == i % length
                    and batch.n_seq_id[i] == 1
                    and batch.seq_id[i][0] == i // length
                    for i in range(batch.n_tokens)
                ),
                "pair dispatch",
            )
            impl.im_begin()
        t = base.clock()
        result = original(batch, outputs, **options)
        elapsed = base.clock() - t
        if prompt:
            ptr = C.POINTER(base.Node)()
            count = impl.im_end(C.byref(ptr))
            graph.append((ptr, count))
        calls.append([int(batch.n_tokens), elapsed, list(result)])
        return result

    with patch.object(e, "_decode_batch", invoke):
        t = base.clock()
        served = e.run(jobs, admit=None)
        elapsed = base.clock() - t
    need(
        len(calls) == 12
        and [x[0] for x in calls] == [length * 2] + [2] * 11
        and len(graph) == 1
        and len(served) == 2
        and all(
            j is served[i]
            and j.tokens == [x[2][i] for x in calls]
            and j.reason == "length"
            and not j.reused
            for i, j in enumerate(jobs)
        ),
        "incomplete pair",
    )
    return {
        "seed": seed,
        "width": length,
        "inputs": base.prior.panel.receipt(ids),
        "output": sha(encode([j.tokens for j in jobs])),
        "wave_ns": elapsed,
        "calls": [c[:2] for c in calls],
        "nodes": base.summarize(*graph[0]),
    }


def decide(records):
    need([(r["seed"], r["width"]) for r in records] == list(CASES), "family holdout")
    result = []
    for r in records:
        n = 2 * r["width"]
        need(
            [v[0] for v in r["calls"]] == [n] + [2] * 11
            and all(type(t) is int and t > 0 for _, t in r["calls"])
            and sum(v[1] for v in r["calls"]) < r["wave_ns"],
            "invalid calls",
        )
        costs = {}
        supported = 0
        shapes = []
        for op, dtype, k, m, rows, depth, fused, count, ns in r["nodes"]:
            need(type(ns) is int and ns >= 0 and count >= 1, "bad node")
            key = op + "/" + dtype
            costs[key] = costs.get(key, 0) + ns
            if (
                key == FAMILY
                and rows == n
                and depth == 1
                and k in (512, 2048, 4096)
                and m >= 512
            ):
                supported += ns
                shapes.append([k, m, count])
        t = r["calls"][0][1]
        need(0 < sum(costs.values()) <= t, "overlapping costs")
        result.append(
            {
                "costs": costs,
                "shapes": sorted(shapes),
                "top": max(costs, key=costs.get),
                "pair_share": supported / t,
                "engine_share": supported / r["wave_ns"],
                "optimistic_2x_saved_ns": supported / 2,
            }
        )
    accepted = all(
        x["top"] == FAMILY
        and x["pair_share"] >= 0.25
        and x["shapes"] == result[0]["shapes"]
        and x["costs"][FAMILY] > max(v for k, v in x["costs"].items() if k != FAMILY)
        for x in result
    )
    return {
        "candidate_family": FAMILY if accepted else None,
        "profiles": result,
        "max_candidates": int(accepted),
        "adopt": False,
        "gpu_effect": None,
    }


if __name__ == "__main__":
    print(encode(measure(sys.argv[1])).decode())
