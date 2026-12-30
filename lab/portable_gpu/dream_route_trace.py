"""Private read-only taps for the pinned, CPU-only four-block experiment."""

import ctypes as C
import sys
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ironmule import ggml_engine as gg
from ironmule._experience_store import encode, sha
from ironmule.gguf_tokenizer import GgufTokenizer

from . import dream_route_data as data
from .dream_match import need

LIBS = {
    "libggml-base": "cea3dfe637eced64511bbc504c4642d70e2971946d123814e433936ae659eb94",
    "libggml-cpu": "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a",
    "libggml": "caeab2987c3d842c9c72dbbab74ddc730ddc78f2c9ef2772df75591bf859f676",
    "libllama": "813534889f057fcce275134570a442b615168311e9bc9c874a59184b764bcbd1",
}
BINDING = "c7b8198ab2967476058c8b87f56fcf9be7ac20aab04fa58cd4917f72d64353d1"
PANEL = "240ec651e844d8e836bb1d7d3a1dbe8eefe0331f2c05a0448649197a1958e40e"
MODES = ("clean", "observe", "swap")
SHAPES = {
    "attn_post_norm": ("MUL", (2048, 2, 1, 1)),
    "logits": ("MUL_MAT", (256, 2, 1, 1)),
    "probs": ("SOFT_MAX", (256, 2, 1, 1)),
    "topk": ("VIEW", (8, 2, 1, 1)),
    "weights_norm": ("DIV", (8, 2, 1, 1)),
    "gate": ("MUL_MAT_ID", (512, 8, 2, 1)),
    "up": ("MUL_MAT_ID", (512, 8, 2, 1)),
    "swiglu": ("GLU", (512, 8, 2, 1)),
    "down": ("MUL_MAT_ID", (2048, 8, 2, 1)),
    "weighted": ("MUL", (2048, 8, 2, 1)),
    "out": ("ADD", (2048, 2, 1, 1)),
}
PROJECT = ("gate", "up", "down")


def loaded(binding):
    need(
        sys.byteorder == "little"
        and C.sizeof(C.c_void_p) == 8
        and data.digest(Path(binding.llama_cpp.__file__)) == BINDING,
        "binding ABI",
    )
    seen = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        bits = line.split(maxsplit=5)
        if len(bits) < 6 or not bits[5].startswith("/"):
            continue
        path = Path(bits[5])
        key = path.name.partition(".so")[0]
        if key.startswith(("libggml", "libllama")):
            seen.add((key, path))
    need(len(seen) == 4 and {k: data.digest(v) for k, v in seen} == LIBS, "CPU ABI")


class Tensor(C.Structure):
    """Prefix through name of ggml_tensor for this exact library only."""


Pointer = C.POINTER(Tensor)
Tensor._fields_ = [
    ("kind", C.c_int),
    ("buffer", C.c_void_p),
    ("ne", C.c_int64 * 4),
    ("nb", C.c_size_t * 4),
    ("op", C.c_int),
    ("params", C.c_int32 * 16),
    ("flags", C.c_int),
    ("src", Pointer * 10),
    ("view", Pointer),
    ("offset", C.c_size_t),
    ("data", C.c_void_p),
    ("name", C.c_char * 64),
]


def read_ids(t):
    need(
        t.kind == 26
        and tuple(t.ne) == (8, 2, 1, 1)
        and tuple(t.nb) == (4, 1024, 2048, 2048)
        and t.data,
        "unexpected ID layout",
    )
    # Only the first eight entries at each row are active.
    raw = b"".join(C.string_at(t.data + 1024 * i, 32) for i in range(2))
    ids = np.frombuffer(raw, dtype="<i4").reshape(2, 8)
    need(
        ids.min() >= 0 and ids.max() < 256 and all(len(set(row)) == 8 for row in ids),
        "bad expert IDs",
    )
    return ids


def label(name, il):
    return (
        ("" if name == "attn_post_norm" else "ffn_moe_") + name + "-" + str(il)
    ).encode()


class Tap:
    def __init__(self, binding):
        loaded(binding)
        self.lib = binding.llama_cpp._lib
        for key, dtype in (
            ("ggml_get_name", C.c_char_p),
            ("ggml_get_data", C.c_void_p),
            ("ggml_op_name", C.c_char_p),
        ):
            f = getattr(self.lib, key)
            f.argtypes = [C.c_int if key == "ggml_op_name" else C.c_void_p]
            f.restype = dtype
        self.names = {label(key, il): (il, key) for il in range(4) for key in SHAPES}
        self.active = False
        self.callback = binding.llama_cpp.ggml_backend_sched_eval_callback(self.capture)

    def start(self):
        self.layers = [{} for _ in range(4)]
        self.pointers = {}
        self.error = None
        self.active = True

    def capture(self, ptr, ask, _):
        if not self.active or self.error is not None:
            return False
        try:
            name = self.lib.ggml_get_name(ptr)
            if name not in self.names:
                return False
            if ask:
                return True
            il, key = self.names[name]
            t = C.cast(ptr, Pointer).contents
            op, shape = SHAPES[key]
            row = self.layers[il]
            need(
                t.name == name
                and tuple(t.ne) == shape
                and t.data
                and self.lib.ggml_get_data(ptr) == t.data
                and self.lib.ggml_op_name(t.op) == op.encode()
                and key not in row,
                "native graph drift",
            )
            if key == "topk":
                self.pointers[il] = (C.addressof(t), t.data)
                row[key] = read_ids(t)
            else:
                need(
                    t.kind == 0
                    and tuple(t.nb)
                    == (
                        4,
                        4 * shape[0],
                        4 * shape[0] * shape[1],
                        4 * shape[0] * shape[1] * shape[2],
                    ),
                    "layout " + key,
                )
                count = int(np.prod(shape))
                row[key] = np.frombuffer(
                    C.string_at(t.data, 4 * count), dtype="<f4"
                ).reshape(2, -1)
                if key in PROJECT:
                    weight = t.src[0].contents
                    src = t.src[2].contents
                    need(
                        weight.name == f"blk.{il}.ffn_{key}_exps.weight".encode()
                        and weight.kind == (13 if key == "down" else 12)
                        and src.name == label("topk", il)
                        and self.pointers[il] == (C.addressof(src), src.data),
                        "unexpected projection binding",
                    )
                    row[key + "_ids"] = read_ids(src)
            return True
        except BaseException as exc:  # noqa: BLE001 - rethrow after the C callback returns.
            self.error = exc
            return False

    def finish(self):
        self.active = False
        if self.error is not None:
            raise self.error
        return [review(row) for row in self.layers]


def review(row):
    need(
        set(row) == set(SHAPES) | {k + "_ids" for k in PROJECT}
        and all(np.isfinite(v).all() for v in row.values()),
        "missing or invalid stage",
    )
    ids = row["topk"]
    for k in PROJECT:
        need(np.array_equal(ids, row[k + "_ids"]), "divergent " + k + " IDs")
    logits = row["logits"].astype(np.float64)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    order = np.argsort(-logits, axis=1, kind="stable")
    need(
        np.array_equal(ids, order[:, :8])
        and np.allclose(probs, row["probs"], rtol=1e-5, atol=1e-8),
        "router reconstruction",
    )
    w = np.take_along_axis(probs, ids, axis=1)
    w /= w.sum(axis=1, keepdims=True)
    need(np.allclose(w, row["weights_norm"], rtol=1e-5, atol=1e-8), "expert weighting")
    weighted = row["down"].reshape(2, 8, 2048) * row["weights_norm"][:, :, None]
    need(weighted.tobytes() == row["weighted"].tobytes(), "per-rank weighting")
    total = weighted[:, 0].copy()
    for i in range(1, 8):
        total += weighted[:, i]
    need(total.tobytes() == row["out"].tobytes(), "ordered expert merge")
    result = {
        "ids": ids.tolist(),
        "stages": {k: [sha(v.tobytes()) for v in a] for k, a in row.items()},
    }
    packet = (
        ids.tobytes() + row["weights_norm"].tobytes() + row["attn_post_norm"].tobytes()
    )
    return result, packet


def context(model, tap):
    lib = gg.bindings()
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
        return gg.GgmlEngine(
            str(model),
            seqs=2,
            seq_ctx=512,
            speculate=False,
            threads=2,
            flash_attn=True,
            kernel_mask=False,
        )


def wave(engine, tap, prompts, answers, steps):
    engine._clear()

    def prefill(both):
        engine._decode(
            [
                (t, j, s, j == len(prompts[s]) - 1)
                for s in both
                for j, t in enumerate(prompts[s])
            ]
        )

    if len(prompts[0]) == len(prompts[1]):
        prefill([0, 1])
    else:
        prefill([0])
        prefill([1])
    for step in range(steps):
        if tap:
            tap.start()
        outputs = engine._decode(
            [(a[step], len(prompts[i]) + step, i, True) for i, a in enumerate(answers)]
        )
        layers = tap.finish() if tap else []
        need(len(outputs) == 2, "missing logits")
        digests = []
        for i in range(2):
            ptr = engine.L.llama_get_logits_ith(engine.ctx, i)
            vec = np.ctypeslib.as_array(ptr, shape=(engine.n_vocab,))
            need(np.isfinite(vec).all(), "nonfinite logits")
            digests.append(sha(vec.tobytes()))
        yield step, digests, layers


def run(model, profile, mode, folder):
    need(mode in MODES, "worker mode")
    data.validate(model)
    with closing(GgufTokenizer(str(model))) as tok:
        panel = data.inputs(tok, profile)
    need(sha(encode(panel)) == PANEL, "unrecognized tokens")
    lib = gg.bindings()
    loaded(lib)
    tap = None if mode == "clean" else Tap(lib)
    with closing(context(model, tap)) as engine:
        loaded(lib)
        need(
            engine.recurrent
            and not engine.gpu_layers
            and not engine.prefix_reuse
            and engine.n_vocab == 248320
            and lib.llama_model_n_layer(engine.model) == 4,
            "CPU excerpt",
        )
        for seed, key, x, y in panel:
            cases = [(key, [1, 0] if mode == "swap" else [0, 1])]
            if mode == "swap" and key == "copy2":
                cases.append(("duplicate", [0, 0]))
            for name, mapping in cases:
                for step, digests, layers in wave(
                    engine,
                    tap,
                    [x[i] for i in mapping],
                    [y[i] for i in mapping],
                    data.STEPS[key],
                ):
                    frame = b"".join(p for _, p in layers)
                    base = f"{seed}-{name}-{step}"
                    result = {
                        "seed": seed,
                        "wave": name,
                        "step": step,
                        "logits": digests,
                        "layers": [r for r, _ in layers],
                        "frame": sha(frame),
                    }
                    if mode == "observe":
                        with (folder / (base + ".bin")).open("xb") as f:
                            f.write(frame)
                    with (folder / (base + ".json")).open("xb") as f:
                        f.write(encode(result) + b"\n")
    loaded(lib)
