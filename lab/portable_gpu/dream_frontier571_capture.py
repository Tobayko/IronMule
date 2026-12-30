"""Capture split prefill and joint decode / arrival tensors on the CPU only."""

import ctypes as C
import os
import resource
import sys
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_matrix413_capture as prior
from . import dream_pairs481_capture as first
from .dream_match import need

PLAN = "35e591e842d3757a1fffb95bdbb0a6e6068b4e3e42a7a5711599540fd4e4a298"
PANEL = (
    (55, 55),
    (55, 26),
    (63, 41),
    (81, 58),
    (27, 27),
    (93, 127),
    (43, 43, 43, 43),
    (46, 26, 38, 21),
    (29, 29, 29, 29, 29, 29, 29, 29),
    (19, 12, 16, 24, 17, 14, 26, 31),
    (15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15),
    (8, 14, 10, 16, 18, 14, 10, 14, 12, 20, 16, 12, 8, 16, 12, 14),
    (19, 19, 19, 19, 19, 19, 19, 13, 13, 13, 13, 13, 13, 13, 13, 13),
    (18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23),
    (48, 48, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8),
    (16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8),
    (16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16),
)
ARRIVALS = {12: 7, 13: 10, 14: 2}
ORDERS = prior.ORDERS
t = prior.t


def prompt(idx, slot):
    slot = 0 if idx >= 18 else slot
    if idx in (15, 18):
        return "Z" if idx == 18 else chr(65 + slot)
    digest = sha(encode([PLAN, idx, slot]))
    forms = (
        "An Messpunkt {a} notierten die Techniker {b} Regentage in der letzten Saison.",
        "The report for plot {a} counts {b} seedlings below the lower bank.",
        "À la borne {a} les visiteurs ont noté {b} signaux en provenance du port.",
        "De la caja {a} salieron {b} piezas con dos ranuras en el lateral.",
    )
    return (
        chr(65 + slot)
        + " "
        + str(idx)
        + " "
        + " ".join(
            forms[(idx + slot + i) % 4].format(
                a=int(digest[2 * i : 2 * i + 2], 16) + 1100,
                b=int(digest[32 + 2 * i : 34 + 2 * i], 16) + 3,
            )
            for i in range(12)
        )
    )


def prompts(tok):
    ids = [
        [
            tok.encode(prompt(i, j), add_special_tokens=False)[:n]
            for j, n in enumerate(shape)
        ]
        for i, shape in enumerate(PANEL)
    ]
    need(
        [tuple(map(len, row)) for row in ids] == list(PANEL)
        and all(len({sha(encode(v)) for v in group}) == 1 for group in ids[18:])
        and len({sha(encode(x)) for row in ids for x in row}) == 167,
        "repeated or truncated input",
    )
    return ids


def context(model, tap):
    lib = t.gg.bindings()
    make = lib.llama_context_default_params

    def configure():
        p = make()
        p.cb_eval = tap.callback
        return p

    with (
        patch.object(lib, "llama_context_default_params", configure)
        if tap
        else nullcontext()
    ):
        return t.gg.GgmlEngine(
            str(model),
            seqs=16,
            seq_ctx=512,
            speculate=False,
            threads=2,
            flash_attn=True,
            kernel_mask=False,
        )


class Segments(first.Segments):
    """Observe up to one newly exhausted slot per physical graph."""

    def capture(self, ptr, ask, extra):
        if not self.active or self.error is not None:
            return False
        try:
            if not ask:
                key = self.names.get(self.lib.ggml_get_name(ptr))
                if key == (0, "attn_post_norm"):
                    need(
                        not self.frames
                        or all(set(r) == set(prior.earlier.STAGES) for r in self.rows),
                        "incomplete graph",
                    )
                    tensor = C.cast(ptr, t.Pointer).contents
                    self.n = self.m = int(tensor.ne[1])
                    need(
                        2 <= self.n <= self.requested - sum(v[0] for v in self.frames)
                        and len(self.frames) < 16,
                        "invalid graph size",
                    )
                    self.rows = [{} for _ in range(prior.earlier.LAYERS)]
                    self.frames.append((self.n, self.rows))
                    self.pointers = {}
                if key is not None:
                    need(self.frames, "missing graph start")
            return prior.Probe.capture(self, ptr, ask, extra)
        except BaseException as exc:  # noqa: BLE001 - never unwind through a native frame
            self.error = exc
            return False


def launch(engine, tap, ids, stream, previous):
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
    times, picks = prior.execution.issue(engine, rows)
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
    return {
        "inputs": [
            sha(encode(int(previous[j]))) if j < old else sha(encode(part))
            for j, part in enumerate(ids)
        ],
        "offsets": offsets,
        "lengths": [1 if j < old else len(part) for j, part in enumerate(ids)],
        "calls": times,
        "output": outputs,
        "frames": frames,
    }, picks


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
        records = prompts(tok)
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
        "private_sha": sha(target.read_bytes()) if observe else None,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    need(len(sys.argv) == 2 and sys.argv[1] in list("012345"), "position")
    sys.stdout.buffer.write(encode(collect(int(sys.argv[1]))) + b"\n")
