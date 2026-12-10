"""Q4G1 (session 20): apply the graph-arena patch to llama.cpp 0c602eb's src/llama-context.{h,cpp} in place.

  python lab/q4/q4g1_apply.py <llama.cpp>/src

llama.cpp keeps two graph arenas, one for batches without outputs and one for batches with. A wave's prefill and its
decode steps (and the decode steps before and after the KV length crosses 256) share the arena with outputs, so each
switch rebuilds the graph into the same tensors with other shapes, and ggml-cuda's CUDA graph for that first node
sees changed properties: the step runs uncaptured and the next one captures again. With LLAMA_GRAPH_SLOTS arenas
(default 4; 2 is llama.cpp's behaviour) a graph is rebuilt in the arena whose last graph had its shape (can_reuse),
so its tensors, its allocation and its CUDA graph come back the same and the CUDA graph replays at once.
"""
from __future__ import annotations

import sys
from pathlib import Path


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


def main(src: Path) -> None:
    h = src / "llama-context.h"
    t = h.read_text()
    t = sub(t, "    std::array<llm_graph_result_ptr, 2> gf_res_prev;\n",
            "    // Q4G1 (IronMule): LLAMA_GRAPH_SLOTS arenas (default 4); from 3 on a graph goes to the arena whose last\n"
            "    // graph had its shape, so its tensors and CUDA graph come back the same\n"
            "    std::vector<llm_graph_result_ptr> gf_res_prev;\n"
            "    std::vector<uint64_t> gf_res_used;\n"
            "    uint64_t gf_res_tick = 0;\n")
    h.write_text(t)

    c = src / "llama-context.cpp"
    t = c.read_text()
    t = sub(t, "        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);\n        for (auto & res : gf_res_prev) {\n",
            "        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);\n"
            "        {\n"
            "            const char * slots = getenv(\"LLAMA_GRAPH_SLOTS\");\n"
            "            gf_res_prev.resize(std::max(2, slots ? atoi(slots) : 4));\n"
            "            gf_res_used.assign(gf_res_prev.size(), 0);\n"
            "        }\n"
            "        for (auto & res : gf_res_prev) {\n")
    t = sub(t, """    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters""", """    llm_graph_result * res = get_gf_res_prev();
    if (gf_res_prev.size() > 2) {
        // Q4G1: the active arena if its graph can be reused, else the arena whose last graph had this shape, else the
        // least recently used one
        size_t pick = gf_res_prev.size();
        for (size_t i = 0; i < gf_res_prev.size() && pick == gf_res_prev.size(); ++i) {
            if (gf_res_prev[i].get() == gf_res_prev_active && !graph_reuse_disable &&
                gf_res_prev_active->can_reuse(graph_params(gf_res_prev_active, ubatch, mctx, gtype))) {
                pick = i;
            }
        }
        for (size_t i = 0; i < gf_res_prev.size() && pick == gf_res_prev.size(); ++i) {
            auto * r = gf_res_prev[i].get();
            if (r != gf_res_prev_active && gf_res_used[i] != 0 && r->can_reuse(graph_params(r, ubatch, mctx, gtype))) {
                pick = i;
            }
        }
        if (pick == gf_res_prev.size()) {
            pick = 0;
            for (size_t i = 1; i < gf_res_prev.size(); ++i) {
                if (gf_res_used[i] < gf_res_used[pick]) {
                    pick = i;
                }
            }
        }
        gf_res_used[pick] = ++gf_res_tick;
        res = gf_res_prev[pick].get();
    }
    auto * gf  = res->get_gf();

    // the new graph parameters""")
    c.write_text(t)
    print("q4g1 applied")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
