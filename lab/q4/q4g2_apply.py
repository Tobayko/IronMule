"""Q4G2 (session 20): on top of Q4G1, reuse a kept graph without building it again (LLAMA_GRAPH_KEEP=1).

  python lab/q4/q4g2_apply.py <llama.cpp>/src

s20's nsys with Q4G1: the wave's first decode step and the step after the KV-256 crossing replay their CUDA graph,
but still pay a 4-5 ms host gap for building the graph again. When an arena other than the active one can reuse its
graph (can_reuse, the test llama.cpp itself trusts for the active one), Q4G2 drops that graph's compute allocations
(tensors of the arena's own context on a COMPUTE buffer, and views of them), resets the scheduler and allocates the
kept graph again; split_graph gives every split a new uid, so ggml-cuda checks the node properties before it replays.
"""
from __future__ import annotations

import sys
from pathlib import Path


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


def main(src: Path) -> None:
    c = src / "llama-context.cpp"
    t = c.read_text()
    t = sub(t, "    llm_graph_result * res = get_gf_res_prev();\n    if (gf_res_prev.size() > 2) {\n",
            "    llm_graph_result * res = get_gf_res_prev();\n    bool q4g2_kept = false;\n    if (gf_res_prev.size() > 2) {\n")
    t = sub(t, """            if (r != gf_res_prev_active && gf_res_used[i] != 0 && r->can_reuse(graph_params(r, ubatch, mctx, gtype))) {
                pick = i;
            }""", """            if (r != gf_res_prev_active && gf_res_used[i] != 0 && !r->inputs.empty() &&
                r->can_reuse(graph_params(r, ubatch, mctx, gtype))) {
                pick = i;
                static const bool keep = getenv("LLAMA_GRAPH_KEEP") && atoi(getenv("LLAMA_GRAPH_KEEP")) != 0;
                q4g2_kept = keep && !graph_reuse_disable;
            }""")
    t = sub(t, """        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();
""", """        n_reused++;
    } else if (q4g2_kept) {
        // Q4G2: the kept graph, allocated again: its own tensors on a compute buffer lose their place first
        // (views first, while their sources still show their buffer)
        ggml_context * ctx = res->get_ctx();
        for (int pass = 0; pass < 2; ++pass) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if ((t->view_src != nullptr) != (pass == 0)) {
                    continue;
                }
                const ggml_tensor * base = t->view_src ? t->view_src : t;
                if (base->buffer != nullptr && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                    t->data   = nullptr;
                    t->buffer = nullptr;
                }
            }
        }
        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
        gf = res->get_gf();
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate kept graph\\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        gf_res_prev_active = res;
        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();
""")
    c.write_text(t)
    print("q4g2 applied")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
