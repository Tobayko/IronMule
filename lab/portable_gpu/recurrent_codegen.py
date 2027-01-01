"""Generate Qwen-specific graph variants from the pinned rollback rule.

Only lab sources in a new destination are touched. This is guarded elimination
of unused state writes, not a new model, a serving flag or a CUDA timing.
"""

from __future__ import annotations

from itertools import product

from ironmule._experience_store import encode, sha

from .dream_native_cpu import CPU, inject, need

MEMORY = "src/llama-memory-recurrent.cpp"
DELTA = "src/models/delta-net-base.cpp"
CONV = "src/llama-graph.cpp"
GATES = ("conv", "delta")
ORIGINAL = {
    MEMORY: "67893e5dbaa16ce7bf0a8a669f7ee4cbc8d2cdffe6ec95e1b2f551356d3f4bce",
    DELTA: "43341b0650d3729ef5585a9087729157e6867d6ade1556d1bfa7928c0b59d63c",
    CONV: "995eb5cb26f9ace83b572d5807b7b9d0149964d60b5acbaca8fe3ee374ddc729",
    "src/models/qwen35.cpp": "923e830962205b214ff624328520296c91262d0d82f75aee2cb592c8d4dab2af",
    "src/models/qwen35moe.cpp": "09b895f635830ae17f5fa8f4a7bd1bb5e18483efbc01e5da73768230ae8d9a25",
}
ARMS = {"baseline": (), "conv": ("conv",), "delta": ("delta",), "both": GATES}
RULE = "cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;"
ARCH = "(model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE)"


def live(n, snapshots):
    """Can any earlier token of this microbatch be restored?"""
    need(type(n) is int and n >= 1 and type(snapshots) is int and snapshots >= 0, "window")
    return 1 < n <= snapshots + 1


def proof():
    """Exhaust the native microbatch range of the bounded study, including the stock case."""
    rows = []
    for capacity, n in product(range(5), range(1, 513)):
        maximum = n - 1 if n <= capacity + 1 else 0
        keep = live(n, capacity)
        need((maximum > 0) == keep, "valid rollback set")
        # Slot 0 contains the final state. A valid partial rewind can only
        # address slots 1 through maximum in this *same* microbatch.
        written = min(n, capacity + 1) if keep else 1
        need(written == maximum + 1, "snapshot coverage")
        rows.append([n, capacity, maximum, written])
    return {"cases": len(rows), "table": sha(encode(rows)), "memory": ORIGINAL[MEMORY]}


def _dead(n):
    return f"({ARCH} && ({n} == 1 || {n} > int64_t(cparams.n_rs_seq) + 1))"


def generate(sources, arm):
    """Select the original final-state-only path independently at each writer."""
    need(arm in ARMS and set(sources) == set(ORIGINAL)
         and all(type(raw) is bytes and sha(raw) == ORIGINAL[k] for k, raw in sources.items()), "upstream bytes")
    mem = sources[MEMORY].decode()
    need(mem.count(RULE) == 1 and mem.count("rollback <= (llama_pos) cell.rs_max") == 1, "rollback rule")
    out = {k: sources[k] for k in (DELTA, CONV)}
    if "conv" in ARMS[arm]:
        out[CONV] = inject(sources[CONV].decode(), "if (cparams.n_rs_seq == 0) {",
                           "if (cparams.n_rs_seq == 0 || " + _dead("n") + ") {").encode()
    if "delta" in ARMS[arm]:
        out[DELTA] = inject(sources[DELTA].decode(), "const bool keep = cparams.n_rs_seq > 0;",
                            "const bool keep = cparams.n_rs_seq > 0 && !" + _dead("n_seq_tokens") + ";").encode()
    return out


# Witness actual operator executions on the CPU, not graph construction.
# The same observation code runs in every arm. One sequential engine, one
# counter writer (index 0), read only between synchronous native calls.
WITNESS = """
static uint64_t im_ops[9];
void im_snapshot_ops(uint64_t * dst) {
    for (int i = 0; i < 9; i++) {
        dst[i] = im_ops[i];
        im_ops[i] = 0;
    }
}
"""
DELTA_COUNT = """
                if (params->ith == 0) {
                    const struct ggml_tensor * v = tensor->src[2];
                    const int64_t n = v->ne[2], width = v->ne[3];
                    const int64_t k = tensor->op_params[0];
                    const int64_t slots = n < k ? n : k;
                    im_ops[0]++;
                    im_ops[1] += n * width;
                    im_ops[2] += width * k;
                    im_ops[3] += width * slots;
                    im_ops[4] += width * slots * v->ne[0] * v->ne[0] * v->ne[1] * 4;
                    im_ops[5] += (n > 1 && n <= 3 && k != 3);
                    im_ops[6] += (n > 3 && k != 1);
                }
"""
CONV_COUNT = """
                if (params->ith == 0 && tensor->ne[0] == 3 && tensor->ne[1] == 3) {
                    im_ops[7]++;
                    im_ops[8] += ggml_nelements(tensor->src[0]) * sizeof(float);
                }
"""


def instrument(cpu):
    need(sha(cpu) == CPU, "CPU source")
    start = "static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {"
    src = inject(cpu.decode(), start, WITNESS + start)
    for name, count in (("gated_delta_net", DELTA_COUNT), ("set_rows", CONV_COUNT)):
        key = f"ggml_compute_forward_{name}(params, tensor);"
        src = inject(src, key, key + count)
    return src.encode()
