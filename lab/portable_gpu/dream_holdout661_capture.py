"""One isolated CPU holdout, keeping request boundaries and native calls distinct."""

import os
import resource
import sys
import time
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_frontier571_capture as source
from .dream_match import need

PLAN = "e707bbcf9ad188f120a785dcb0769c075972628fda657271159be67dc16c55b1"
PANEL = (
    (55, 55),
    (55, 26),
    (88, 57),
    (34, 67),
    (49, 49, 49, 49),
    (35, 43, 23, 29),
    (21, 21, 21, 21, 21, 21, 21, 21),
    (14, 14, 26, 26, 18, 18, 10, 10),
    (11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11),
    (7, 7, 7, 7, 15, 15, 15, 15, 11, 11, 11, 11, 19, 19, 19, 19),
    (23, 23, 23, 23, 23, 23, 23, 9, 9, 9, 9, 9, 9, 9, 9, 9),
    (12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 19, 19, 19, 19, 19, 19),
    (61, 61, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11),
    (27, 27, 27, 27, 27, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17),
    (14, 14, 14, 14, 14, 14, 14, 14, 14, 21, 21, 21, 21, 21, 21, 21),
)
ARRIVALS = {10: 7, 11: 10, 12: 2, 13: 5, 14: 9}
ORDERS = source.ORDERS
prior = source.prior
t = source.t
Segments = source.Segments
context = source.context


def mark():
    return [
        time.monotonic_ns(),
        time.thread_time_ns(),
        time.process_time_ns(),
        time.thread_time_ns(),
        time.monotonic_ns(),
    ]


def prompt(index, slot):
    digest = sha(encode([PLAN, index, slot]))
    forms = (
        "def sample_{x}(n):\n    return [u * {y} for u in range(n) if u % 3]\n",
        "Prüfe für den Träger {x} die Belastung von {y} Newton und nenne die fehlende Maßangabe. ",
        "Find the smallest multiple of {x} that exceeds {y} and justify the bound. ",
        "Write the maintenance procedure for switch {x} in cabin {y}. Include the reason for each step. ",
        "SELECT id, AVG(signal) FROM data_{x} GROUP BY id HAVING COUNT(*) >= {y};\n",
    )
    return f"ID {index:02} {slot:02} " + "".join(
        forms[(index + slot + i) % len(forms)].format(
            x=101 + int(digest[2 * i : 2 * i + 2], 16),
            y=1001 + int(digest[32 + 2 * i : 34 + 2 * i], 16),
        )
        for i in range(12)
    )


def prompts(tok):
    texts = [[prompt(i, j) for j in range(len(p))] for i, p in enumerate(PANEL)]
    start = mark()
    ids = [
        [
            tok.encode(text, add_special_tokens=False)[:n]
            for text, n in zip(row, p, strict=True)
        ]
        for row, p in zip(texts, PANEL, strict=True)
    ]
    stop = mark()
    need(
        [tuple(map(len, row)) for row in ids] == list(PANEL)
        and len({sha(encode(x)) for row in ids for x in row}) == 144,
        "non-unique or short prompt",
    )
    return ids, [start, stop]


def measured(engine, rows, marks):
    """Sample the ordinary CPU batch. Keep verification time out of the native interval."""
    decode = engine.L.llama_decode
    need(engine._argmax_only is None and len(marks) == 1, "wrong CPU path")

    def invoke(ctx, batch):
        marks.append(mark())
        need(
            len(marks) == 3 and ctx == engine.ctx and batch.n_tokens == len(rows),
            "unexpected call",
        )
        for i, (token, pos, slot, last) in enumerate(rows):
            need(
                batch.n_seq_id[i] == 1
                and batch.seq_id[i][0] == slot
                and batch.token[i] == token
                and batch.pos[i] == pos
                and bool(batch.logits[i]) == last,
                "altered batch",
            )
        marks.append(mark())
        status = decode(ctx, batch)
        marks.append(mark())
        need(status == 0, "native error")
        return status

    with patch.object(engine.L, "llama_decode", invoke):
        marks.append(mark())
        picks = engine._decode(rows, evict=False)
        marks.append(mark())
    need(len(marks) == 6, "missing native charge")
    return picks


def launch(engine, tap, ids, stream, previous):
    marks = [mark()]
    old = len(previous)
    offsets = [len(part) if j < old else 0 for j, part in enumerate(ids)]
    rows = []
    for j, part in enumerate(ids):
        if j < old:
            rows.append((previous[j], len(part), j, True))
        else:
            rows.extend(
                (token, i, j, i + 1 == len(part)) for i, token in enumerate(part)
            )
    need(2 <= len(rows) <= 256 and 0 <= old < len(ids) <= 16, "unbounded call")
    if tap is not None:
        tap.begin(len(rows))
    picks = measured(engine, rows, marks)
    frames = tap.snapshot(stream) if tap is not None else []
    outputs = [
        prior.earlier.worker.previous.fingerprint(engine, i)
        for i, tok in enumerate(rows)
        if tok[-1]
    ]
    need(
        [v[1] for v in outputs] == [sha(encode(int(k))) for k in picks]
        and len(picks) == len(ids),
        "changed selection",
    )
    doc = {
        "inputs": [
            sha(encode(int(previous[j]))) if j < old else sha(encode(part))
            for j, part in enumerate(ids)
        ],
        "offsets": offsets,
        "lengths": [1 if j < old else len(part) for j, part in enumerate(ids)],
        "calls": [marks[3][4], marks[4][0]],
        "output": outputs,
        "frames": frames,
    }
    marks.append(mark())
    doc["marks"] = marks
    return doc, picks


def play(engine, tap, ids, stream):
    records = []
    for i, parts in enumerate(ids):
        engine._clear()
        picks = []
        if i in ARRIVALS:
            before, picks = launch(engine, tap, parts[: ARRIVALS[i]], stream, [])
            records.append(before)
        after, _ = launch(engine, tap, parts, stream, picks)
        records.append(after)
    return records


def collect(order):
    need(
        type(order) is int
        and 0 <= order < len(ORDERS)
        and os.sched_getaffinity(0) == {0, 1}
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "CPU-only execution",
    )
    model = Path("/model")
    t.data.validate(model)
    lib = t.gg.bindings()
    t.loaded(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        records, tokenization = prompts(tok)
    observe = ORDERS[order] == "B"
    tap = Segments(lib) if observe else None
    target = Path("/out/private.bin")
    with (
        closing(context(model, tap)) as engine,
        target.open("xb") if observe else nullcontext() as stream,
    ):
        t.loaded(lib)
        need(
            engine.settings["flash_attn"]
            and not engine.settings["kv_unified"]
            and not engine.prefix_reuse
            and engine.n_vocab == 248320
            and engine.seqs == 16
            and not engine.gpu_layers
            and engine.recurrent
            and lib.llama_model_n_layer(engine.model) == 4,
            "CPU excerpt",
        )
        outputs = play(engine, tap, records, stream)
        if stream is not None:
            stream.flush()
            os.fsync(stream.fileno())
        t.loaded(lib)
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "index": order,
        "role": ORDERS[order],
        "plan": PLAN,
        "model": t.data.EXCERPT,
        "records": outputs,
        "tokenization": tokenization,
        "private_sha": sha(target.read_bytes()) if observe else None,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    need(len(sys.argv) == 2 and sys.argv[1] in list("012345"), "position")
    sys.stdout.buffer.write(encode(collect(int(sys.argv[1]))) + b"\n")
