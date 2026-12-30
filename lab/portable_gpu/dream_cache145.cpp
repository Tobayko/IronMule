// Model-free diagnostic for the pinned llama.cpp hybrid cache metadata.
// No weights, graph, model context or inference. Only CPU index inputs exist.
#include "llama-model.h"
#include "llama-memory-hybrid.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <vector>

namespace {
constexpr int capacity = 1024;
constexpr int streams = 16;
constexpr int sections = GGML_MROPE_SECTIONS;
void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "line %u\n", at.line());
        throw std::runtime_error("invalid cache witness");
    }
}
int read16(FILE * in) {
    uint16_t x;
    check(std::fread(&x, sizeof(x), 1, in) == 1);
    return x;
}
void emit(int64_t value) {
    check(value >= 0 && value <= 65535);
    const auto x = static_cast<uint16_t>(value);
    check(std::fwrite(&x, sizeof(x), 1, stdout) == 1);
}
struct Row {
    int id;
    llama_pos pos;
    int output;
};
using Rows = std::vector<Row>;
Rows sequence(int s, int start, int count) {
    Rows rows;
    for (int i = 0; i < count; ++i) {
        rows.push_back({s, start + i, i + 1 == count});
    }
    return rows;
}

struct Result {
    int last = -1;
    int pad = -1;
};

struct Cache {
    llama_memory_hybrid mem;
    llama_kv_cache & kv;
    llama_memory_recurrent & rs;
    llama_batch_allocr alloc{sections};
    llama_vocab vocab;
    llama_batch_ext input{512, 1, 1, streams, &mem, 1024, sections};

    explicit Cache(const llama_model & model) :
        mem(model, true, GGML_TYPE_F16, GGML_TYPE_F16, false, capacity, 0,
            LLAMA_SWA_TYPE_NONE, GGML_TYPE_F32, GGML_TYPE_F32,
            streams, streams, 0, false, false),
        kv(*mem.get_mem_attn()), rs(*mem.get_mem_recr()) {
        check(kv.get_n_stream() == streams && kv.get_size() == capacity && rs.size == streams);
    }

    void reset() {
        mem.clear(false);
        for (int s = 0; s < streams; ++s) {
            check(kv.seq_pos_max(s) == -1 && rs.seq_pos_max(s) == -1 &&
                  kv.get_cells(s).get_used() == 0 && rs.cells.at(s).tail == -1);
        }
    }

    void erase(int s, int end) {
        check(mem.seq_rm(s, 0, end));
        if (end < 0) {
            check(kv.seq_pos_max(s) == -1 && rs.seq_pos_max(s) == -1);
        }
    }

    // Only public cache APIs. Compare scalar metadata with both graph input tensors.
    Result apply_part(llama_memory_hybrid_context & ctx, const Rows & rows,
                      unsigned & offset, bool report) {
        const auto & b = ctx.get_ubatch();
        const auto n = b.n_tokens;
        check(n && n <= rows.size() - offset && b.n_pos == sections && b.n_seqs > 0);
        check(ctx.apply());
        auto * a = ctx.get_attn();
        auto * r = ctx.get_recr();
        ggml_context_ptr temp(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
        check(temp != nullptr);
        auto * k = a->build_input_k_idxs(temp.get(), b);
        auto * v = a->build_input_v_idxs(temp.get(), b);
        check(k->type == GGML_TYPE_I64 && v->type == GGML_TYPE_I64 &&
              ggml_nelements(k) == n && ggml_nelements(v) == n);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(
            temp.get(), ggml_backend_cpu_buffer_type()));
        check(buf != nullptr && k->data && v->data && k->data != v->data);
        std::fill_n(static_cast<int64_t *>(k->data), n, -1);
        std::fill_n(static_cast<int64_t *>(v->data), n, -2);
        a->set_input_k_idxs(k, &b);
        a->set_input_v_idxs(v, &b);
        if (report) {
            emit(n);
            emit(b.n_seqs);
            emit(a->get_n_kv());
            emit(r->get_head());
            emit(r->get_n_rs());
            emit(r->get_rs_z() + 1);
        }
        Result result;
        for (unsigned i = 0; i < n; ++i) {
            const auto & row = rows.at(offset++);
            check(b.n_seq_id[i] == 1 && b.seq_id[i][0] == row.id && b.output[i] == row.output);
            check(b.pos[i] == row.pos && b.pos[n+i] == row.pos &&
                  b.pos[2*n+i] == row.pos && b.pos[3*n+i] == 0);
            auto key = static_cast<const int64_t *>(k->data)[i];
            auto value = static_cast<const int64_t *>(v->data)[i];
            check(key == value && key >= 0 && key / capacity == row.id);
            const int ix = static_cast<int>(key % capacity);
            const auto & cells = kv.get_cells(row.id);
            check(cells.seq_has(ix, row.id) && cells.pos_get(ix) == row.pos &&
                  cells.seq_pos_get(row.id).contains({row.pos, ix}));
            if (report) {
                emit(key);
                emit(value);
            }
            if ((i + 1) % b.n_seq_tokens == 0) {
                check(kv.seq_pos_max(row.id) == row.pos && rs.seq_pos_max(row.id) == row.pos);
            }
            result = {ix, static_cast<int>(a->get_n_kv())};
        }
        if (report) {
            for (unsigned j = 0; j < r->get_n_rs(); ++j) {
                emit(r->s_copy(j));
            }
            for (int id = 0; id < streams; ++id) {
                const int tail = rs.cells.at(id).tail;
                if (tail >= 0) {
                    const auto & cell = rs.cells.at(tail);
                    check(cell.has_seq_id(id) && cell.seq_id.size() == 1 &&
                          cell.pos == kv.seq_pos_max(id));
                }
                emit(tail + 1);
            }
        }
        return result;
    }

    Result submit(const Rows & rows, bool report = false, bool abandon = false) {
        check(!rows.empty() && rows.size() <= 512);
        input.clear();
        std::array<int,streams> prev{};
        for (int s = 0; s < streams; ++s) {
            prev[s] = kv.seq_pos_max(s);
            check(prev[s] == rs.seq_pos_max(s));
        }
        for (const auto & row : rows) {
            const int i = input.add_token(row.id);
            check(i >= 0 && input.set_token_id(i, row.pos + 1) &&
                  input.set_token_pos(i, &row.pos) && input.set_output(i, row.output));
        }
        check(alloc.init(input, vocab, false));
        auto plan = mem.init_batch(alloc, 512, false);
        check(plan && plan->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        for (int s = 0; s < streams; ++s) {
            check(kv.seq_pos_max(s) == prev[s] && rs.seq_pos_max(s) == prev[s]);
        }
        if (abandon) {
            return {};
        }
        auto * ctx = dynamic_cast<llama_memory_hybrid_context *>(plan.get());
        check(ctx != nullptr);
        unsigned offset = 0;
        Result result;
        do {
            result = apply_part(*ctx, rows, offset, report);
        } while (ctx->next());
        check(offset == rows.size());
        if (report) {
            emit(0);
        }
        return result;
    }
};

void replay(Cache & cache, FILE * in) {
    const int waves = read16(in);
    check(waves == 17);
    for (int w = 0; w < waves; ++w) {
        cache.reset();
        const int count = read16(in);
        check(count && count <= 512);
        std::vector<Rows> calls(count);
        std::array<int, streams> last{};
        last.fill(-1);
        for (int c = 0; c < count; ++c) {
            int n = read16(in);
            check(n && n <= 512);
            for (int j = 0; j < n; ++j) {
                Row row{read16(in),read16(in),read16(in)};
                check(row.id < streams && row.pos < capacity && row.output <= 1);
                last.at(row.id) = c;
                calls[c].push_back(row);
            }
        }
        for (int c = 0; c < count; ++c) {
            cache.submit(calls[c], true);
            for (int s = 0; s < streams; ++s) {
                if (last[s] == c) {
                    cache.erase(s,-1);
                }
            }
        }
        check(cache.rs.used == 0);
    }
    check(std::fgetc(in) == EOF && std::feof(in) && std::fclose(in) == 0);
}

void history(Cache & cache) {
    emit(0xc146);
    for (int order : {0,1}) {
        for (int id : {0,1,7,15}) {
            for (int j : {0,1}) {
                int early = order ^ j;
                cache.reset();
                cache.submit(sequence(id,0,4));
                if (early) cache.erase(id,2);
                cache.submit(sequence(id,4,2));
                if (!early) cache.erase(id,2);
                emit(id);
                emit(early);
                const auto & active = cache.kv.get_cells(id).seq_pos_get(id);
                check(active.size() == 4 && cache.rs.seq_pos_max(id) == 5);
                for (auto [pos, index] : active) {
                    emit(pos);
                    emit(index);
                }
                for (int p : {6,7,8}) {
                    emit(cache.submit(sequence(id,p,1)).last);
                }
            }
        }
    }
    emit(0xc147);
    for (int order : {0,1}) {
        for (int id : {0,1,7,15}) {
            for (int prefix : {55,255}) {
                for (int delta : {-1,0,1,2,3}) {
                    for (int j : {0,1,2}) {
                        const int arm = order ? 2-j : j;
                        auto fill = [&] {
                            cache.reset();
                            cache.submit(sequence(id == 0 ? 1 : 0,0,prefix + delta));
                            cache.submit(sequence(id,0,prefix));
                        };
                        fill();
                        const auto next = sequence(id,prefix,1);
                        if (arm != 0) cache.submit(next,false,true);
                        if (arm == 2) fill();
                        const auto & active = cache.kv.get_cells(id).seq_pos_get(id);
                        check(active.size() == static_cast<size_t>(prefix));
                        for (int i = 0; i < prefix; ++i) check(active.contains({i,i}));
                        const auto result = cache.submit(next);
                        emit(id);
                        emit(prefix);
                        emit(delta+1);
                        emit(arm);
                        emit(result.last);
                        emit(result.pad);
                    }
                }
            }
        }
    }
    emit(0xc148);
}
} // namespace

int main() {
    static_assert(std::endian::native == std::endian::little);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
    }, nullptr);
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35MOE, llama_model_params{}));
    check(model != nullptr && model->hparams.n_layer_all == 0);
    model->hparams.rope_type = LLAMA_ROPE_TYPE_IMROPE;
    check(model->hparams.n_pos_per_embd() == sections);
    Cache cache(*model);
    FILE * in = std::fopen("/schedule","rb");
    check(in);
    emit(0xc145);
    replay(cache, in);
    history(cache);
    return std::fflush(stdout) != 0;
}
