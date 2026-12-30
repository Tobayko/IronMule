"""Read-only final-block observations for the pinned V86 CPU reader."""

import ctypes as C

import numpy as np
from ironmule._experience_store import encode, sha

from . import dream_sequence_trace as prior
from .dream_match import need

# Shape prefix before the token/output dimension. Remaining dimensions are one.
FULL = {
    "Qcur_full-3": ("MUL_MAT", (8192,)),
    "Qcur-3": ("ROPE", (256, 16)),
    "Kcur_raw": ("MUL_MAT", (512,)),
    "Vcur-3": ("MUL_MAT", (512,)),
    "Vcur_view": ("RESHAPE", (256, 2)),
    "Kcur-3": ("ROPE", (256, 2)),
    "attn_pregate-3": ("RESHAPE", (4096,)),
    "gate_sigmoid-3": ("UNARY", (4096,)),
    "attn_gated-3": ("MUL", (4096,)),
    "attn_output-3": ("MUL_MAT", (2048,)),
}
HEAD = {
    "attn_residual-3": ("ADD", (2048,)),
    "attn_post_norm-3": ("MUL", (2048,)),
    "ffn_moe_logits-3": ("MUL_MAT", (256,)),
    "ffn_moe_probs-3": ("SOFT_MAX", (256,)),
    "ffn_moe_weights_norm-3": ("DIV", (8,)),
    "ffn_moe_gate-3": ("MUL_MAT_ID", (512, 8)),
    "ffn_moe_up-3": ("MUL_MAT_ID", (512, 8)),
    "ffn_moe_swiglu-3": ("GLU", (512, 8)),
    "ffn_moe_down-3": ("MUL_MAT_ID", (2048, 8)),
    "ffn_moe_out-3": ("ADD", (2048,)),
    "ffn_gate-3": ("MUL_MAT", (512,)),
    "ffn_up-3": ("MUL_MAT", (512,)),
    "ffn_swiglu-3": ("GLU", (512,)),
    "ffn_shexp-3": ("MUL_MAT", (2048,)),
    "shared_expert_gate-3": ("MUL_MAT", (1,)),
    "ffn_shexp_gated-3": ("MUL", (2048,)),
    "ffn_out-3": ("ADD", (2048,)),
    "l_out-3": ("ADD", (2048,)),
    "result_norm": ("MUL", (2048,)),
    "result_output": ("MUL_MAT", (248320,)),
}


def observe(t, op, spec, rows):
    expected, prefix = spec
    shape = (*prefix, rows, *((1,) * (3 - len(prefix))))
    strides = (4, *(4 * np.cumprod(shape[:-1])))
    need(
        op == expected
        and t.kind == 0
        and rows in (1, 2, 26, 29, 52, 55, 149, 298)
        and tuple(t.ne) == shape
        and tuple(t.nb) == strides
        and t.data,
        "unverified final node",
    )
    flat = np.frombuffer(C.string_at(t.data, int(np.prod(shape)) * 4), dtype="<f4")
    need(np.isfinite(flat).all(), "nonfinite final node")
    return flat.reshape(rows, -1)


class Reader(prior.Reader):
    def __init__(self, binding):
        super().__init__(binding)
        self.names.update({name.encode(): (3, name) for name in (*FULL, *HEAD)})

    def start(self, group, policy, selected):
        need(
            1 <= len(selected) <= 2
            and selected == sorted(set(selected))
            and 0 <= selected[0] <= selected[-1] < len(group) * group[0][3],
            "invalid selection",
        )
        self.selected = selected
        self.nodes = {}
        super().start(group, policy)

    def record(self, t, b, key, op):
        if b != 3:
            return super().record(t, b, key, op)
        if key == "Kcur-3" and op == "MUL_MAT":
            key = "Kcur_raw"
        if key == "Vcur-3" and op == "RESHAPE":
            key = "Vcur_view"
        need(key not in self.nodes, "duplicated final node")
        if key in FULL:
            self.nodes[key] = observe(t, op, FULL[key], self.n)
        else:
            self.nodes[key] = observe(t, op, HEAD[key], len(self.selected))

    def finish(self):
        old = super().finish()
        need(set(self.nodes) == set(FULL) | set(HEAD), "missing final node")
        for idx, row in enumerate(old):
            end = (idx + 1) * self.size - 1
            sl = slice(end + 1 - self.size, end + 1)
            row["all"] = {k: sha(self.nodes[k][sl].tobytes()) for k in FULL}
            row["last"] = {k: sha(self.nodes[k][end].tobytes()) for k in FULL}
            row["head"] = None
            if end in self.selected:
                i = self.selected.index(end)
                row["head"] = {k: sha(self.nodes[k][i].tobytes()) for k in HEAD}
        out = []
        for i in range(len(self.selected)):
            v = self.nodes["result_output"][i]
            out.append([sha(v.tobytes()), sha(encode(int(v.argmax())))])
        self.nodes = {}
        return old, out
