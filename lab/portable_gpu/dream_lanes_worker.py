"""CPU-only, native simultaneous-ready pairs. Each lane owns its context."""

import hashlib
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from time import monotonic_ns as now

from ironmule._experience_store import encode, sha

from . import dream_lanes as plan
from . import pair_first_worker as probe
from . import paired_35b

need = plan.require


def wave(pool, engines, ids, lead, arm):
    """Measure from common release to picks, including dispatch and joins."""
    control = arm in plan.CONTROL
    pre, gen = plan.FACTORS.get(arm, (0, 0))
    lanes = [engines[0]] * 2 if control else engines[1:]
    slots = [0, 1] if control else [0, 0]
    for e in [engines[0]] if control else lanes:
        e._clear()
    order = (lead, 1 - lead)
    outputs = [[], []]
    stamps = [[], []]
    start = now()

    def call(items, first):
        rows = []
        for i in items:
            if first:
                rows.extend(
                    (t, k, slots[i], k + 1 == len(ids[i])) for k, t in enumerate(ids[i])
                )
            else:
                rows.append(
                    (outputs[i][-1], len(ids[i]) + len(outputs[i]) - 1, slots[i], True)
                )
        before = now() - start
        picks = lanes[items[0]]._decode(rows)
        after = now() - start
        for i, tok in zip(items, picks, strict=True):
            outputs[i].append(int(tok))
            stamps[i].append([before, after])

    def step(first, parallel):
        items = [i for i in order if first or not lanes[i].eog(outputs[i][-1])]
        if not items:
            return False
        if parallel:
            jobs = [pool.submit(call, [i], first) for i in items]
            for job in jobs:
                job.result(timeout=30)
        elif control and not first:
            # Batched greedy picks, one ongoing row per live request.
            call(sorted(items), False)
        else:
            for i in items:
                call([i], first)
        return True

    step(True, pre)
    for _ in range(31):
        if not step(False, gen):
            break
    return {"arm": arm, "ns": now() - start, "calls": stamps, "tokens": outputs}


def worker(model, seeds):
    need(
        seeds in plan.STAGES
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0",
        "CPU only",
    )
    with model.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == probe.MODEL, "model")
    cores = sorted(os.sched_getaffinity(0))[:2]
    need(len(cores) == 2, "CPU allocation")
    os.sched_setaffinity(0, cores)
    from ironmule import ggml_binary
    from ironmule.ggml_engine import GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    native = ggml_binary.identity()["sha256"]
    need(native.keys() == probe.CPU_LIBS, "backend")
    with ExitStack() as stack:
        tokenizer = stack.enter_context(closing(GgufTokenizer(str(model))))
        engines = []
        for n in (2, 1, 1):
            e = stack.enter_context(
                closing(
                    GgmlEngine(
                        str(model),
                        seqs=n,
                        seq_ctx=256,
                        threads=n,
                        speculate=False,
                        kv_unified=False,
                        flash_attn=True,
                        model=engines[0].model if engines else None,
                    )
                )
            )
            need(
                not e.gpu_layers
                and e.recurrent
                and not e.prefix_reuse
                and not e.shared
                and not e.speculate
                and e.seqs
                == e.L.llama_n_threads(e.ctx)
                == e.L.llama_n_threads_batch(e.ctx)
                == n
                and e._owns_model == (not engines)
                and all(
                    e.ctx != q.ctx and e.memory != q.memory and e.model == q.model
                    for q in engines
                ),
                "context isolation",
            )
            engines.append(e)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        barrier = threading.Barrier(2, timeout=10)
        jobs = [pool.submit(barrier.wait) for _ in range(2)]
        for job in jobs:
            job.result()
        rows = []
        for seed, lead, order in plan.blocks(seeds):
            tasks = paired_35b._workload(seed)[1][-1]
            ids = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": t.prompt}],
                    add_generation_prompt=True,
                    tokenize=True,
                    enable_thinking=False,
                )
                for t in tasks
            ]
            need(
                list(map(len, ids)) == [55, 26]
                and sorted(os.sched_getaffinity(0)) == cores,
                "input",
            )
            runs = [wave(pool, engines, ids, lead, a) for a in plan.ORDERS[order]]
            rows.append(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "prompts": sha(encode(ids)),
                    "runs": runs,
                }
            )
        with model.open("rb") as f:
            need(
                hashlib.file_digest(f, "sha256").hexdigest() == probe.MODEL
                and ggml_binary.identity()["sha256"] == native,
                "runtime drift",
            )
        return {
            "cores": cores,
            "native": native,
            "model": probe.MODEL,
            "rows": rows,
            **plan.DENY,
        }


if __name__ == "__main__":
    print(encode(worker(Path(sys.argv[1]), plan.STAGES[int(sys.argv[2])])).decode())
