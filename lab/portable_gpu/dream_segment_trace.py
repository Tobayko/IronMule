"""One-stream taps. Align by absolute token index, including recurrent hand-offs."""

import ctypes as C

import numpy as np

from ironmule._experience_store import sha

from . import dream_sequence_trace as seq
from .dream_match import need

old = seq.old
t = old.trace
PRIVATE = {**t.LIBS, "libggml-cpu": old.READER}
loaded = old.verify_reader
EXTRA = {
    "attn_norm": ("MUL", (2048,)),
    "conv_input": ("CONCAT", ()),
    "conv_output_raw": ("SSM_CONV", (8192,)),
    "q_conv_predelta": ("SCALE", (128, 16)),
    "k_conv_predelta": ("SCALE", (128, 16)),
    "gate": ("MUL", (32,)),
    "beta_sigmoid": ("UNARY", (1, 32)),
    "state_predelta": ("RESHAPE", ()),
    "new_state": ("VIEW", ()),
    "attn_output": ("VIEW", (128, 32)),
    "z": ("MUL_MAT", (4096,)),
    "linear_attn_out": ("MUL_MAT", (2048,)),
    "attn_residual": ("ADD", (2048,)),
}
STATE = ("state_predelta", "new_state")
FFN = (
    "attn_post_norm",
    "logits",
    "probs",
    "topk",
    "weights_norm",
    "gate",
    "up",
    "swiglu",
    "down",
    "out",
)
PREFIX = tuple("r_" + k for k in EXTRA if k not in STATE)
ORDER = (*PREFIX, *FFN, "residual_out")
BOUND = old.BOUNDARY[-1:] + old.CACHE


def tensor(v, key, op, n):
    expected, prefix = EXTRA[key]
    if key in STATE:
        shape = (128, 128, 32, 1)
    elif key == "conv_input":
        shape = (n + 3, 8192, 1, 1)
    else:
        shape = (*prefix, n, *([1] * (3 - len(prefix))))
    need(
        v.data
        and v.kind == 0
        and op == expected
        and tuple(v.ne) == shape
        and tuple(v.nb) == (4, *(4 * np.cumprod(shape[:-1]))),
        "unverified state " + key,
    )
    a = np.frombuffer(C.string_at(v.data, 4 * int(np.prod(shape))), dtype="<f4")
    need(np.isfinite(a).all(), "nonfinite recurrence")
    if key in STATE:
        return a
    if key == "conv_input":
        return a.reshape(8192, n + 3).T.copy()
    return a.reshape(n, -1)


class Reader(seq.Reader):
    def __init__(self, binding):
        old.Reader.__init__(self, binding)
        self.binding = binding
        for b in range(3):
            self.names.update({t.label(k, b): (b, k) for k in FFN})
            self.names.update({f"{k}-{b}".encode(): (b, "r_" + k) for k in EXTRA})
        self.pool = {}

    def start(self, start, n, slot, mask):
        loaded(self.binding)
        need(
            not self.active
            and slot in (0, 1)
            and mask in range(8)
            and (start, n) in ((0, 55), (0, 26), (0, 29), (26, 29), (29, 26)),
            "unexpected segment",
        )
        self.n = self.m = n
        self.locations = 512 * slot + np.arange(start, start + n)
        self.mask = mask
        self.rows = [{} for _ in range(3)]
        self.boundary = {}
        self.pointers = {}
        self.parents = {}
        self.error = None
        self.lib.prefill_begin(mask)
        self.active = True

    def record(self, v, b, name, op):
        if not name.startswith("r_"):
            return old.Reader.record(self, v, b, name, op)
        key = name[2:]
        row = self.rows[b]
        need(name not in row, "repeated recurrent node")
        row[name] = tensor(v, key, op, self.n)
        if key == "state_predelta":
            self.pointers[b, "prepared"] = (C.addressof(v), v.data)
        if key in ("new_state", "attn_output"):
            parent = v.src[0].contents
            state = parent.src[5].contents
            offset = self.n * 4096 * 4 if key == "new_state" else 0
            need(
                self.lib.ggml_op_name(parent.op) == b"GATED_DELTA_NET"
                and parent.kind == 0
                and parent.data
                and parent.params[0] == 1
                and tuple(parent.ne) == (4096, self.n + 128, 1, 1)
                and self.pointers[b, "prepared"] == (C.addressof(state), state.data)
                and v.data == parent.data + offset,
                "unbound recurrent state",
            )
            identity = C.addressof(parent), parent.data
            need(
                self.parents.setdefault(b, identity) == identity,
                "two recurrent parents",
            )

    def index(self, a):
        h = sha(a.tobytes())
        return self.pool.setdefault(h, len(self.pool))

    def finish(self):
        self.active = False
        calls = np.empty((3, 2, 256), dtype="<i4")
        self.lib.prefill_end(calls.ctypes.data)
        if self.error is not None:
            raise self.error
        need(set(self.boundary) == set(old.CACHE + old.BOUNDARY), "missing edge")
        layers = []
        for b, row in enumerate(self.rows):
            row["residual_out"] = self.boundary[old.BOUNDARY[b]]
            need(
                set(row) == set(ORDER) | {"r_state_predelta", "r_new_state"},
                "stage coverage",
            )
            raw = row["r_conv_input"]
            conv = [self.index(raw[:3]), self.index(raw[-3:])]
            row["r_conv_input"] = raw[3:]
            state = [self.index(row["r_" + k]) for k in STATE]
            ids = row["topk"]
            old.check_calls(ids, self.mask, b, calls[b])
            stages = {k: [self.index(x) for x in row[k]] for k in ORDER}
            ranks = [[self.index(x) for x in token] for token in row["down"]]
            layers.append(
                {
                    "ids": ids.astype("u1").tobytes().hex(),
                    "workers": [seq.bits(v > 0) for v in calls[b]],
                    "conv": conv,
                    "state": state,
                    "stages": stages,
                    "ranks": ranks,
                }
            )
        edge = {k: [self.index(x) for x in self.boundary[k]] for k in BOUND}
        self.boundary = {}
        self.rows = []
        return {"layers": layers, "edge": edge}
