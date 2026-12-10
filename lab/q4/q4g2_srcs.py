"""Q4G2 fix (session 20c): keep each arena's node sources as built, and put them back before a kept graph is allocated.

  python lab/q4/q4g2_srcs.py <llama.cpp>/src          (after q4g1_apply.py and q4g2_apply.py)

ggml_backend_sched_split_graph points a node's src at the scheduler's copy of an input from another backend
(ggml-backend.cpp: node->src[j] = tensor_id_copy(...)), in the caller's graph. Those copies live in the scheduler's
context, which the next split frees, so a kept graph's sources dangle (s20c's first run: GET_ROWS saw a src1 that
was not I32). The sources as built are saved before the first allocation and restored before every later one.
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
    t = sub(t, "llm_graph_result * llama_context::process_ubatch(",
            "// Q4G2: each arena's node sources as built (the scheduler rewrites them to its own copies)\n"
            "static std::map<const void *, std::vector<ggml_tensor *>> q4g2_srcs;\n\n"
            "llm_graph_result * llama_context::process_ubatch(")
    t = sub(t, "            if (r != gf_res_prev_active && gf_res_used[i] != 0 && !r->inputs.empty() &&\n",
            "            if (r != gf_res_prev_active && gf_res_used[i] != 0 && !r->inputs.empty() && q4g2_srcs.count(r) &&\n")
    t = sub(t, "        gf = res->get_gf();\n        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {\n",
            "        gf = res->get_gf();\n"
            "        {\n"
            "            const auto & saved = q4g2_srcs[res];\n"
            "            GGML_ASSERT(saved.size() == (size_t) ggml_graph_n_nodes(gf) * GGML_MAX_SRC);\n"
            "            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {\n"
            "                for (int j = 0; j < GGML_MAX_SRC; ++j) {\n"
            "                    ggml_graph_node(gf, i)->src[j] = saved[(size_t) i * GGML_MAX_SRC + j];\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {\n")
    t = sub(t, """        //LLAMA_LOG_INFO("graph build time: %.3f ms\\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
""", """        //LLAMA_LOG_INFO("graph build time: %.3f ms\\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        {
            auto & saved = q4g2_srcs[res];
            saved.resize((size_t) ggml_graph_n_nodes(gf) * GGML_MAX_SRC);
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    saved[(size_t) i * GGML_MAX_SRC + j] = ggml_graph_node(gf, i)->src[j];
                }
            }
        }
""")
    # graph_optimize runs on views of the caller's graph (split->graph = ggml_graph_view(graph, ...)), so the node
    # order can change too: keep it beside the sources, and put it back first
    t = sub(t, "static std::map<const void *, std::vector<ggml_tensor *>> q4g2_srcs;\n",
            "static std::map<const void *, std::vector<ggml_tensor *>> q4g2_srcs;\n"
            "static std::map<const void *, std::vector<ggml_tensor *>> q4g2_order;\n")
    t = sub(t, "            const auto & saved = q4g2_srcs[res];\n",
            "            const auto & order = q4g2_order[res];\n"
            "            GGML_ASSERT(order.size() == (size_t) ggml_graph_n_nodes(gf));\n"
            "            std::copy(order.begin(), order.end(), ggml_graph_nodes(gf));\n"
            "            const auto & saved = q4g2_srcs[res];\n")
    t = sub(t, "            auto & saved = q4g2_srcs[res];\n",
            "            q4g2_order[res].assign(ggml_graph_nodes(gf), ggml_graph_nodes(gf) + ggml_graph_n_nodes(gf));\n"
            "            auto & saved = q4g2_srcs[res];\n")
    c.write_text(t)
    print("q4g2 srcs applied")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
