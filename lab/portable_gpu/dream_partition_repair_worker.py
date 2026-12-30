"""Isolated greedy CPU follow-up to a partition-dependent answer.

The two-stream reader and both intervention switches are the original
V88 instruments. The requests, comparisons and actual greedy feedback
are new. All runs start with a clear context. No serving changes.
"""

import os
import resource
import sys
import time
from contextlib import closing

from ironmule._experience_store import encode, sha

from . import dream_partition_worker as origin
from . import dream_router_panel as panel
from . import dream_router_trace as reader
from .dream_match import need

base = origin.base
clock = time.monotonic_ns
PAIRS = ((9, 13), (4, 9))
SIZE = 55
CLEAN = origin.origin.STOCK
LINKED = reader.PRIVATE["libggml-cpu"]


def prompts(tok, i):
    if i < 2:
        ids, _, _ = origin.origin.prompts(tok, 7)
        return [ids[k] for k in PAIRS[i]]
    if i == 2:
        return origin.origin.prompts(tok, 18)[0]

    def fresh(slot):
        if i == 3:
            return " ".join(
                f"Plan {slot + 731}. Le train du matin a {3 + j} places libres au prochain arrêt, selon le relevé de midi."
                for j in range(12)
            )
        return " ".join(
            f"Zug {slot + 381} bringt im Abschnitt {j} sechs neue Kisten zum Bahnhof. Das Lager führt täglich Buch."
            for j in range(12)
        )

    return [tok.encode(fresh(s), add_special_tokens=False)[:SIZE] for s in (0, 1)]


def agenda(probe):
    for swap in (0, 1):
        for arm in panel.ARMS if probe else panel.ARMS[:1]:
            for role in ("A", "B", "AA", "B", "A", "AA"):
                yield role, arm, ("equal", 0, 0, arm if role == "B" else "serial", swap)


def issue(e, rows, positions):
    need(
        positions == [i for i, v in enumerate(rows) if v[-1]], "wrong output positions"
    )
    native, picks = origin.issue(e, rows)
    digests = origin.origin.trace.previous.w.head.trial.logits(e, positions, picks)
    return (
        native,
        picks,
        [[v, sha(encode(t))] for v, t in zip(digests, picks, strict=True)],
    )


def run_pair(engine, tap, spec, ids):
    role, arm, key = spec
    _, _, _, treatment, swap = key
    engine._clear()
    streams = [{"calls": [], "decode": []} for _ in range(2)]
    answers = [[], []]
    steps = []
    began = clock()
    for group, actions, positions in panel.schedule("equal", treatment, swap == 1):
        if tap:
            tap.start(group, actions, positions)
        batch = [
            (ids[j][pos], pos, slot, pos + 1 == SIZE)
            for j, slot, start, n in group
            for pos in range(start, start + n)
        ]
        native, picks, values = issue(engine, batch, positions)
        steps.append(
            {
                "native": native,
                "input": [sha(encode(ids[j])) for j, _, _, _ in group],
                "slots": [slot for _, slot, _, _ in group],
                "rows": len(batch),
            }
        )
        if tap:
            traces, captured = tap.finish()
            need(captured == values, "reader changed output")
        for idx, (s, slot, start, n) in enumerate(group):
            answers[s].append(picks[idx])
            record = {
                "span": [start, n],
                "selected": positions,
                "slot": slot,
                "output": values[idx],
                "spare": None,
            }
            if tap:
                record["trace"] = traces[idx]
            streams[s]["calls"].append(record)
    # Reuse actual selected tokens. No externally supplied continuations.
    for step in (0, 1):
        indices = [s ^ swap for s in range(2)]
        tokens = [answers[j][-1] for j in indices]
        need(all(not engine.eog(t) for t in tokens), "premature end")
        batch = [(token, SIZE + step, i, True) for i, token in enumerate(tokens)]
        native, picks, values = issue(engine, batch, [0, 1])
        steps.append(
            {
                "native": native,
                "input": [sha(encode([v])) for v in tokens],
                "slots": [0, 1],
                "rows": 2,
            }
        )
        for i, j in enumerate(indices):
            streams[j]["decode"].append(values[i])
            answers[j].append(picks[i])
    return {
        "arm": arm,
        "role": role,
        "case": {"key": list(key), "streams": streams},
        "answers": answers,
        "span": [began, clock()],
        "steps": steps,
    }


def run(binary, stage, i):
    need(
        stage in ("stock", "reader")
        and binary == (CLEAN if stage == "stock" else LINKED)
        and 0 <= i < 5,
        "unknown experiment",
    )
    probe = stage == "reader"
    model, identity = base.setup(binary)
    lib = reader.t.gg.bindings()
    verify = reader.loaded if probe else reader.t.loaded
    verify(lib)
    with closing(reader.t.GgufTokenizer(str(model))) as tok:
        ids = prompts(tok, i)
    need(ids[0] != ids[1] and [len(v) for v in ids] == [SIZE, SIZE], "invalid pair")
    tap = reader.Reader(lib) if probe else None
    with closing(reader.t.context(model, tap)) as e:
        verify(lib)
        need(
            e.settings["flash_attn"]
            and not e.settings["kv_unified"]
            and not e.gpu_layers
            and not e.prefix_reuse
            and e.n_vocab == 248320
            and e.recurrent
            and e._argmax_only is None
            and not e.pack
            and e.seqs == 2
            and e.seq_ctx == 512
            and lib.llama_model_n_layer(e.model) == 4,
            "wrong context",
        )
        identity["sequences"] = 2
        identity["context"] = 512
        records = [run_pair(e, tap, item, ids) for item in agenda(probe)]
        verify(lib)
    verify(lib)
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "stage": stage,
        "index": i,
        "identity": identity,
        "inputs": base.prior.panel.receipt(ids),
        "records": records,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    sys.stdout.buffer.write(
        encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))) + b"\n"
    )
