"""One private CPU process per instrument, recording paired, forced trajectories."""

import os
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_prefill_trace as observe
from .dream_match import need

trace = observe.trace
MASKS = (7, 0, 1, 6, 2, 5, 4, 3)


def panels(reader):
    for seed in trace.data.SEEDS:
        for wave in ("copy2", "tail2"):
            for mode in ("serial", "joint"):
                masks = MASKS if wave == "copy2" else MASKS[:2]
                for mask in masks if reader and mode == "joint" else (7,):
                    yield seed, wave, mode, mask


def calls(prompts, mode, clone):
    a, b = prompts
    n = len(b)
    need(
        (len(a), n) in ((149, 149), (55, 26)) and mode in ("serial", "joint"),
        "input shape",
    )
    b = a[:n] if clone else b

    def rows(ids, seq, start=0):
        return [(t, j + start, seq, j == len(ids) - 1) for j, t in enumerate(ids)]

    if mode == "serial":
        return [rows(a, 0), rows(b, 1)]
    parts = [rows(a[:n], 0) + rows(b, 1)]
    if len(a) > n:
        parts.append(rows(a[n:], 0, n))
    return parts


def output(e, i):
    a = e.L.llama_get_logits_ith(e.ctx, i)
    need(a, "missing distribution")
    vec = np.ctypeslib.as_array(a, shape=(e.n_vocab,)).copy()
    need(np.isfinite(vec).all(), "nonfinite logits")
    return vec


def wave(e, tap, x, y, mode, mask, clone):
    e._clear()
    parts = calls(x, mode, clone)
    if tap:
        tap.start(
            len(x[1]) if mode == "joint" else len(x[0]),
            2 if mode == "joint" else 1,
            mask,
        )
    need(len(e._decode(parts[0])) == (2 if mode == "joint" else 1), "first prefill")
    snapshot = tap.finish() if tap else {}
    first = output(e, next(i for i, row in enumerate(parts[0]) if row[3]))
    final = first
    for part in parts[1:]:
        need(len(e._decode(part)) == 1, "second prefill")
        if mode == "joint":
            final = output(e, len(part) - 1)
    vectors = [first, final]
    both = []
    for step in (0, 1):
        need(
            len(
                e._decode(
                    [(ans[step], len(x[s]) + step, s, True) for s, ans in enumerate(y)]
                )
            )
            == 2,
            "paired continuation",
        )
        vectors.append(output(e, 0))
        both.append(sha(output(e, 1).tobytes()))
    endpoint = {"first": [sha(a.tobytes()) for a in vectors], "second": both}
    return snapshot, endpoint, vectors


def run(model, profile, reader):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "outside private environment",
    )
    trace.data.validate(model)
    lib = trace.gg.bindings()
    verifier = observe.verify_reader if reader else trace.loaded
    verifier(lib)
    with closing(trace.GgufTokenizer(str(model))) as tok:
        panel = trace.data.inputs(tok, profile)
    need(sha(encode(panel)) == trace.PANEL, "tokens changed")
    index = {(s, k): (x, y) for s, k, x, y in panel}
    tap = observe.Reader(lib) if reader else None
    tests = list(panels(reader))
    result = []
    with closing(trace.context(model, tap)) as e:
        need(
            e.settings["flash_attn"]
            and not e.settings["kv_unified"]
            and not e.gpu_layers
            and e.recurrent
            and not e.prefix_reuse
            and e.n_vocab == 248320
            and lib.llama_model_n_layer(e.model) == 4,
            "nonstandard excerpt context",
        )
        for reverse in (False, True):
            for seed, wave_name, mode, mask in tests[::-1] if reverse else tests:
                x, y = index[seed, wave_name]
                states = [None, None]
                ends = [None, None]
                vec = [None, None]
                kept = []
                for clone in (1, 0) if reverse else (0, 1):
                    states[clone], ends[clone], vec[clone] = wave(
                        e, tap, x, y, mode, mask, clone
                    )
                    if reader:
                        kept.append([r["down"] for r in tap.rows])
                pair = list(zip(*vec, strict=True))
                row = {
                    "key": [seed, wave_name, mode, mask],
                    "reverse": reverse,
                    "ends": ends,
                    "max_abs": [
                        float(np.max(np.abs(a.astype(np.float64) - b))) for a, b in pair
                    ],
                    "same_argmax": [bool(a.argmax() == b.argmax()) for a, b in pair],
                }
                if reader:
                    row.update(
                        states=states,
                        changed=[
                            observe.mismatch(a, b) for a, b in zip(*kept, strict=True)
                        ],
                    )
                result.append(row)
                del kept
    verifier(lib)
    return result


if __name__ == "__main__":
    need(len(sys.argv) == 4 and sys.argv[3] in ("reader", "stock"), "worker mode")
    print(
        encode(
            run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "reader")
        ).decode()
    )
