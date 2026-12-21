"""Install the AM1 v2 context hook in an isolated pinned llama.cpp tree."""

from hashlib import sha256
from pathlib import Path

_SOURCE = {
    "llama-context.cpp": "ff55e24811e890f8bce2f91bdfd36249f22477f64a0621037a807103abfd012d",
    "llama-context.h": "304b11fbccafded2c5fcfffee723a2804482639609770ac7f99434bf2cd2528f",
}

_API = r"""
// IronMule AM1 v2. The caller opts into compact rows on its decode thread.
static thread_local bool ironmule_argmax_only = false;

extern "C" bool ironmule_reduce_cuda(
        ggml_backend_t backend, const ggml_tensor * logits, int n_rows, int n_vocab, int32_t * tokens);

extern "C" LLAMA_API int ironmule_argmax_only_version();
extern "C" LLAMA_API void ironmule_set_argmax_only(int on);
extern "C" LLAMA_API int32_t ironmule_get_argmax_token(llama_context * ctx, int32_t row);

extern "C" LLAMA_API int ironmule_argmax_only_version() { return 2; }

extern "C" LLAMA_API void ironmule_set_argmax_only(int on) {
    ironmule_argmax_only = on != 0;
}

extern "C" LLAMA_API int32_t ironmule_get_argmax_token(llama_context * ctx, int32_t row) {
    return ctx ? ctx->ironmule_argmax_token(row) : -1;
}

static bool ironmule_argmax_cuda_backend(ggml_backend_t backend) {
    auto * dev = ggml_backend_get_device(backend);
    auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
}
"""

_GETTER = r"""
int32_t llama_context::ironmule_argmax_token(int32_t i) {
    if (!ironmule_tokens_ready || ironmule_tokens.empty()) {
        return -1;
    }
    const int64_t row = i < 0 ? int64_t(n_outputs) + i :
        size_t(i) < output_ids.size() ? output_ids[i] : -1;
    if (row < 0 || row >= n_outputs || size_t(row) >= ironmule_tokens.size()) {
        return -1;
    }
    if (!output_swaps.empty()) {
        synchronize();
        output_reorder();
    }
    return ironmule_tokens[row];
}
"""

_COPY = r"""
                bool compact = false;
                if (ironmule_argmax_only && sampling.samplers.empty() &&
                        // Recurrent sequences can be split into several microbatches.
                        // Preserve the same output offset and reorder map as full logits.
                        n_outputs_prev >= 0 && n_outputs_prev + n_outputs <= n_outputs_all &&
                        n_vocab > 0 && n_vocab <= std::numeric_limits<int>::max() &&
                        n_outputs <= std::numeric_limits<int>::max() &&
                        t_logits->type == GGML_TYPE_F32 && ggml_is_contiguous(t_logits) &&
                        t_logits->ne[0] == n_vocab && t_logits->ne[1] == n_outputs &&
                        t_logits->ne[2] == 1 && t_logits->ne[3] == 1 &&
                        t_logits->data && t_logits->buffer && ironmule_argmax_cuda_backend(backend_res)) {
                    if (ironmule_tokens.empty()) {
                        ironmule_tokens.assign(n_outputs_all, -1);
                    }
                    int32_t * first = ironmule_tokens.data() + n_outputs_prev;
                    int32_t * last = first + n_outputs;
                    compact = ironmule_reduce_cuda(backend_res, t_logits, n_outputs, n_vocab, first) &&
                        std::all_of(first, last, [n_vocab](int32_t t) { return t >= 0 && t < n_vocab; });
                    if (!compact) {
                        std::fill(first, last, -1);
                    }
                }
                if (!compact) {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
"""

_REORDER = r"""
        const bool compact0 = ironmule_tokens_ready && ironmule_tokens[i0] >= 0;
        const bool compact1 = ironmule_tokens_ready && ironmule_tokens[i1] >= 0;
        if (logits.size > 0) {
            float * row0 = logits.data + i0*n_vocab;
            float * row1 = logits.data + i1*n_vocab;
            if (!compact0 && !compact1) {
                std::swap_ranges(row0, row0 + n_vocab, row1);
            } else if (compact0 && !compact1) {
                std::copy_n(row1, n_vocab, row0);
            } else if (!compact0 && compact1) {
                std::copy_n(row0, n_vocab, row1);
            }
        }
        if (ironmule_tokens_ready) {
            std::swap(ironmule_tokens[i0], ironmule_tokens[i1]);
        }
"""


def _once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError("unexpected modern llama context structure")
    return source.replace(old, new)


def _cpp(source: str) -> str:
    source = _once(source, "#include <unordered_map>\n", "#include <unordered_map>\n" + _API)
    source = _once(source, "float * llama_context::get_logits() {", _GETTER + "\nfloat * llama_context::get_logits() {")
    source = _once(source, "    return logits.data;\n", """    if (ironmule_tokens_ready &&
            std::any_of(ironmule_tokens.begin(), ironmule_tokens.end(), [](int32_t t) { return t >= 0; })) {
        return nullptr;
    }
    return logits.data;
""")
    source = _once(source, "        return logits.data + j*model.vocab.n_tokens();",
                   """        if (ironmule_tokens_ready && size_t(j) < ironmule_tokens.size() && ironmule_tokens[j] >= 0) {
            return nullptr;
        }
        return logits.data + j*model.vocab.n_tokens();""")
    for signature in (
        "int llama_context::decode(const llama_batch_ext & batch_inp) {",
        "int llama_context::encode(const llama_batch_ext & batch_inp) {",
        "uint32_t llama_context::output_reserve(int32_t n_outputs) {",
        "size_t llama_context::state_read_data(llama_io_read_i & io) {",
    ):
        source = _once(source, signature, signature + "\n    ironmule_tokens.clear();\n    ironmule_tokens_ready = false;")
    copy = "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));"
    source = _once(source, copy, _COPY.strip("\n"))
    finish = "    // wait for the computation to finish (automatically done when obtaining the model output)"
    source = _once(source, finish, "    ironmule_tokens_ready = !ironmule_tokens.empty();\n\n" + finish)
    reorder = """        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }
"""
    return _once(source, reorder, _REORDER.lstrip("\n"))


def instrument(tree: Path) -> None:
    """Patch the two pristine context files. The caller links ironmule_reduce_cuda."""
    src = Path(tree) / "src"
    originals = {name: (src / name).read_bytes() for name in _SOURCE}
    for name, digest in _SOURCE.items():
        if sha256(originals[name]).hexdigest() != digest:
            raise ValueError(f"wrong modern llama context revision for {name}")

    cpp = _cpp(originals["llama-context.cpp"].decode())
    header = originals["llama-context.h"].decode()
    getter = "    float * get_logits_ith(int32_t i);"
    header = _once(header, getter, getter + "\n    int32_t ironmule_argmax_token(int32_t i);")
    row_map = "    std::vector<int32_t> output_ids;"
    header = _once(header, row_map, """    std::vector<int32_t> ironmule_tokens;
    bool ironmule_tokens_ready = false;
""" + row_map)
    (src / "llama-context.cpp").write_text(cpp, encoding="utf-8")
    (src / "llama-context.h").write_text(header, encoding="utf-8")
