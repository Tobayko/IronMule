"""Private, CPU-only wave observer. No HTTP, persistent engine changes or retries."""

import json
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_wave as plan

trace, need = plan.trace, plan.need
probe = trace.probe


def check(e):
    probe._clean(e)
    need(
        e.recurrent
        and not e.prefix_reuse
        and not e.shared
        and not e.speculate
        and not e.gpu_layers
        and e.seqs == 16
        and e.seq_ctx == 1024
        and not e.settings["kv_unified"]
        and not e.pack
        and e.pilot is None
        and not e.prefill_batch_long
        and e.L.llama_n_threads(e.ctx) == e.L.llama_n_threads_batch(e.ctx) == 2,
        "execution mode",
    )


def measure(e, inputs, tasks, key):
    from ironmule.ggml_engine import Job

    check(e)
    before = probe._counts(e)
    cuts = plan.SPLITS.get(key, ())
    cut = []
    group = e._prefill_groups
    decode = e._decode_batch
    calls = []

    def ablate(fresh):
        groups = list(group(fresh))
        targets = {
            n: max(
                i for i, g in enumerate(groups) if len(g) == 2 and len(g[0][1].ids) == n
            )
            for n in cuts
        }
        for i, g in enumerate(groups):
            if i in targets.values():
                cut.append(len(g[0][1].ids))
                yield g[:1]
                yield g[1:]
            else:
                yield g

    def observe(batch, outputs, **options):
        mode = "P" if batch.pos[0] == 0 else "D"
        if key in "PD" and mode != key:
            return decode(batch, outputs, **options)
        begin = time.monotonic_ns()
        picks = decode(batch, outputs, **options)
        end = time.monotonic_ns()
        rows = [
            [
                int(batch.token[i]),
                int(batch.pos[i]),
                int(batch.seq_id[i][0]),
                bool(batch.logits[i]),
            ]
            for i in range(batch.n_tokens)
        ]
        need(
            all(batch.n_seq_id[i] == 1 for i in range(len(rows)))
            and list(outputs) == [i for i, r in enumerate(rows) if r[3]],
            "native layout",
        )
        calls.append((mode, begin, end, rows, list(picks)))
        return picks

    streams = [[] for _ in tasks]
    jobs = [
        Job(
            ids.copy(),
            t.limit,
            emit=lambda token, s=s: s.append((token, time.monotonic_ns())),
        )
        for ids, t, s in zip(inputs, tasks, streams, strict=True)
    ]
    with ExitStack() as stack:
        if cuts:
            stack.enter_context(patch.object(e, "_prefill_groups", ablate))
        if key not in "AX":
            stack.enter_context(patch.object(e, "_decode_batch", observe))
        start = time.monotonic_ns()
        served = e.run(jobs, admit=None)
        elapsed = time.monotonic_ns() - start
    check(e)
    need(
        len(jobs) == len(served) and sorted(cut) == sorted(cuts), "missing intervention"
    )
    records = []
    for job, done, events, ids in zip(jobs, served, streams, inputs, strict=True):
        need(
            job is done
            and job.ids == ids
            and not job.reused
            and job.tokens == [x[0] for x in events],
            "delivery",
        )
        records.append(
            [
                job.tokens,
                job.reason,
                job.first_ns - start,
                [t - start for _, t in events],
                job.finished_ns - start,
            ]
        )
    return {
        "arm": key,
        "jobs": records,
        "ns": elapsed,
        "cuts": cut,
        "counts": {k: x - before[k] for k, x in probe._counts(e).items()},
        "calls": [
            [
                mode,
                a - start,
                b - start,
                sha(encode(rows)),
                [r[2] for r in rows if r[3]],
                picks,
            ]
            for mode, a, b, rows, picks in calls
        ],
    }


def collect(model, design):
    pin = trace.build.LIBS["ggml-cpu"]
    header = trace.cpu(model, pin)
    from ironmule.ggml_engine import GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    records = []
    with (
        closing(GgufTokenizer(str(model))) as tok,
        closing(
            GgmlEngine(
                str(model),
                seqs=16,
                seq_ctx=1024,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as e,
    ):
        e.prefill_batch = True
        check(e)
        negative = trace.render(tok, trace.prompts._workload(73999)[0][0][0])
        sentinel = int(e._prefill(negative, 0))
        e._clear()
        for seed, name, direction, order in plan.schedule():
            print(seed, name, direction, order, file=sys.stderr, flush=True)
            tasks = plan.tasks(seed, name)
            ids = [trace.render(tok, t) for t in tasks]
            need(
                len(set(map(tuple, ids))) == len(tasks)
                and sum(map(len, ids)) <= 1024
                and design["loads"][f"{seed}.{name}"]
                == sha(encode([[x.key, x.prompt, x.expected, x.limit] for x in tasks])),
                "tasks",
            )
            runs = []
            for key in order:
                row = measure(e, ids, tasks, key)
                need(row["ns"] <= design["deadline_ns"], "budget")
                runs.append(row)
            records.append(
                {
                    "block": [seed, name, direction, order],
                    "inputs": [sha(encode(x)) for x in ids],
                    "runs": runs,
                }
            )
        end = int(e._prefill(negative, 0))
        e._clear()
        check(e)
    need(sentinel == end and trace.cpu(model, pin) == header, "drift")
    return {
        **header,
        "negative": [sentinel, end],
        "rows": records,
        "plan": sha(encode(design)),
    }


if __name__ == "__main__":
    path, design = sys.argv[1:]
    print(encode(collect(Path(path), json.loads(Path(design).read_bytes()))).decode())
