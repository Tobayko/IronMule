// CPU-only diagnostic. Exercise the unmodified llama allocator, never a model.
#include "llama-batch.h"
#include "llama-vocab.h"
#include <bit>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {
void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("invalid native split");
    }
}

uint16_t starts(llama_batch_allocr &alloc, unsigned mask, bool sequential) {
    alloc.split_reset();
    unsigned emitted = 0;
    unsigned first = 0;
    while (emitted != mask) {
        const auto batch = alloc.split_equal(512, sequential, 0);
        require(batch.n_tokens > 0 && batch.n_tokens <= 16 &&
                batch.n_tokens == batch.n_seqs && batch.n_seq_tokens == 1 &&
                batch.n_seqs_unq == batch.n_tokens && batch.equal_seqs());
        for (unsigned j = 0; j < batch.n_tokens; ++j) {
            require(emitted != mask && batch.n_seq_id[j] == 1);
            const int expected = std::countr_zero(mask ^ emitted);
            require(batch.seq_id[j][0] == expected && batch.seq_id_unq[j] == expected &&
                    batch.token[j] == expected + 1 && batch.output[j] == 1 &&
                    batch.pos[j] == 5 + static_cast<int>((expected * 17 + mask) % 119));
            if (j == 0) {
                first |= 1U << expected;
            }
            emitted |= 1U << expected;
        }
    }
    require(alloc.get_n_used() == alloc.get_n_tokens() &&
            alloc.get_out_ids().size() == alloc.get_n_tokens());
    return static_cast<uint16_t>(first);
}
} // namespace

int main() {
    static_assert(std::endian::native == std::endian::little);
    llama_vocab vocab;
    llama_batch_allocr alloc(1);
    llama_batch_ext input(16, 1, 1, 16, nullptr, 64, 1);
    for (unsigned mask = 1; mask < 65536; ++mask) {
        input.clear();
        for (int id = 0; id < 16; ++id) {
            if (!(mask & (1U << id))) {
                continue;
            }
            const int idx = input.add_token(id);
            const llama_pos pos = 5 + (id * 17 + mask) % 119;
            require(idx >= 0 && input.set_token_id(idx, id + 1) &&
                    input.set_token_pos(idx, &pos) && input.set_output(idx, true));
        }
        require(alloc.init(input, vocab, false));
        const uint16_t row[] = { starts(alloc, mask, true), starts(alloc, mask, false) };
        require(std::fwrite(row, sizeof(row), 1, stdout) == 1);
    }
    return std::fflush(stdout) != 0;
}
