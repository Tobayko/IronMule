// CPU-only witness for synthetic host calls. The output is one row count per
// allocator segment. No model, cache, real tokens or shared memory are used.
#include "llama-batch.h"
#include "llama-vocab.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <source_location>
#include <vector>

namespace {
void require(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "line %u\n", at.line());
        throw std::runtime_error("invalid host replay");
    }
}
uint16_t read16(FILE * in) {
    uint16_t x;
    require(std::fread(&x, sizeof(x), 1, in) == 1);
    return x;
}
void write16(uint16_t x) {
    require(std::fwrite(&x, sizeof(x), 1, stdout) == 1);
}
struct Row {
    int id;
    llama_pos pos;
    int output;
};
} // namespace

int main() {
    static_assert(std::endian::native == std::endian::little);
    FILE * in = std::fopen("/schedule", "rb");
    require(in != nullptr);
    llama_vocab vocab;
    llama_batch_allocr alloc(1);
    llama_batch_ext input(512, 1, 1, 16, nullptr, 1024, 1);
    const auto waves = read16(in);
    require(waves > 0 && waves <= 64);
    for (unsigned w = 0; w < waves; ++w) {
        std::array<int, 16> next = {};
        const auto calls = read16(in);
        require(calls > 0 && calls <= 512);
        for (unsigned c = 0; c < calls; ++c) {
            input.clear();
            const auto count = read16(in);
            require(count && count <= 512);
            std::vector<Row> original;
            std::vector<int32_t> outputs;
            for (int i = 0; i < count; ++i) {
                Row r{read16(in), read16(in), read16(in)};
                require(r.id < 16 && r.output <= 1 && r.pos == next.at(r.id)++);
                if (r.output) {
                    outputs.push_back(i);
                }
                original.push_back(r);
                const int idx = input.add_token(r.id);
                require(idx == i && input.set_token_id(idx, i + 1) &&
                        input.set_token_pos(idx, &r.pos) && input.set_output(idx, r.output));
            }
            require(!outputs.empty() && alloc.init(input, vocab, false));
            alloc.split_reset();
            int offset = 0;
            while (offset < count) {
                const auto part = alloc.split_equal(512, true, 0);
                require(part.n_tokens > 0 && part.n_tokens <= count - unsigned(offset) &&
                        part.n_seqs == part.n_seqs_unq && part.equal_seqs() &&
                        part.n_tokens == part.n_seq_tokens * part.n_seqs);
                for (unsigned j = 0; j < part.n_tokens; ++j) {
                    const auto & r = original.at(offset);
                    require(part.n_seq_id[j] == 1 && part.seq_id[j][0] == r.id &&
                            part.pos[j] == r.pos && part.output[j] == r.output &&
                            part.token[j] == offset + 1);
                    ++offset;
                }
                write16(part.n_tokens);
            }
            require(alloc.get_n_used() == alloc.get_n_tokens() && alloc.get_out_ids() == outputs);
            write16(0);
        }
    }
    require(std::fgetc(in) == EOF && std::feof(in) && std::fclose(in) == 0);
    return std::fflush(stdout) != 0;
}
