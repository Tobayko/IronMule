"""Read the actual Q4 input at the first prefill of the archived CPU schedule.

Only the fixed four-block image is admissible. Binary panels stay in the
private worker directory. This is neither a timing run nor a serving test.
"""

import ctypes as C
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_prefill_trace as observe
from . import dream_router_worker as worker
from .dream_match import need

panel = worker.panel
t = worker.t
STAGES = ("attn_post_norm", "topk", "gate", "up")
LAYERS = 3


def jobs():
    for key in panel.jobs(False):
        mode, _, _, arm, rep = key
        if mode in ("equal", "mixed") and arm == "stock" and rep < 2:
            yield key


class Boundary(t.Tap):
    """Use the stock shared libraries, with read-only observation callbacks."""

    def __init__(self, binding):
        super().__init__(binding)
        self.names = {
            t.label(key, layer): (layer, key)
            for key in STAGES
            for layer in range(LAYERS)
        }

    def begin(self, n):
        need(n in (52, 110) and not self.active, "unexpected size")
        self.n = self.m = n
        self.rows = [{} for _ in range(LAYERS)]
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
            layer, stage = self.names[name]
            tensor = C.cast(ptr, t.Pointer).contents
            need(
                tensor.name == name
                and tensor.data
                and self.lib.ggml_get_data(ptr) == tensor.data,
                "unbound value",
            )
            observe.Reader.record(
                self, tensor, layer, stage, self.lib.ggml_op_name(tensor.op).decode()
            )
            if stage in ("gate", "up"):
                source = tensor.src[1].contents
                need(
                    source.kind == 0
                    and source.data
                    and tuple(source.ne) == (2048, 1, self.n, 1)
                    and tuple(source.nb) == (4, 8192, 8192, 8192 * self.n),
                    "foreign input shape",
                )
                need(
                    C.string_at(source.data, 8192 * self.n)
                    == self.rows[layer]["attn_post_norm"].tobytes(),
                    "foreign input",
                )
            return True
        except BaseException as exc:  # noqa: BLE001 - never unwind through ctypes
            self.error = exc
            return False

    def finish(self, stream):
        self.active = False
        if self.error is not None:
            raise self.error
        snapshots = []
        for layer in self.rows:
            need(set(layer) == set(STAGES), "partial observation")
            x = layer["attn_post_norm"].tobytes()
            need(
                len(x) == 8192 * self.n and stream.write(x) == len(x), "partial export"
            )
            snapshots.append(
                [
                    {k: sha(v[sl].tobytes()) for k, v in layer.items()}
                    for sl in (slice(0, self.n // 2), slice(self.n // 2, None))
                ]
            )
        return snapshots


def inspect(engine, tap, key, prompts, stream):
    mode, _, _, arm, rep = key
    group, mask, positions = next(panel.schedule(mode, arm, rep == 1))
    n = group[0][3]
    need(
        [v[1] for v in group] == [0, 1]
        and [v[2:] for v in group] == [(0, n)] * 2
        and positions == [n - 1, 2 * n - 1]
        and mask == 0,
        "different order",
    )
    engine._clear()
    tap.begin(2 * n)
    batch = [
        (prompts[logical][0][i], i, slot, i == n - 1)
        for logical, slot, _, _ in group
        for i in range(n)
    ]
    ids = engine._decode(batch)
    records = tap.finish(stream)
    logits = [worker.previous.fingerprint(engine, pos) for pos in positions]
    need(
        [v[1] for v in logits] == [sha(encode(int(x))) for x in ids], "output mismatch"
    )
    return {"case": list(key), "outputs": logits, "stages": records}


def run(model, out):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "invalid environment",
    )
    t.data.validate(model)
    lib = t.gg.bindings()
    t.loaded(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        prompts = panel.inputs(tok)
    need(
        sha(encode(panel.prev.receipt(prompts)) + b"\n") == worker.INPUTS,
        "different prompt schedule",
    )
    tap = Boundary(lib)
    with closing(t.context(model, tap)) as engine, out.open("xb") as stream:
        t.loaded(lib)
        need(
            engine.settings["flash_attn"]
            and not engine.settings["kv_unified"]
            and not engine.prefix_reuse
            and engine.n_vocab == 248320
            and not engine.gpu_layers
            and engine.recurrent
            and lib.llama_model_n_layer(engine.model) == 4,
            "CPU excerpt",
        )
        rows = [
            inspect(engine, tap, key, panel.prev.paired(prompts, *key[:3]), stream)
            for key in jobs()
        ]
        need(
            len(rows) == 16 and stream.tell() == 8 * (110 + 52) * LAYERS * 8192,
            "incomplete capture",
        )
        stream.flush()
        os.fsync(stream.fileno())
    t.loaded(lib)
    return {"records": rows, "image": t.data.EXCERPT, "frames": t.data.digest(out)}


if __name__ == "__main__":
    print(encode(run(Path("/model"), Path("/out/inputs.bin"))).decode())
