// Isolate the signedness and saturation limits of the CPU inspector.
#include "candidate.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>

namespace {
using Bytes = std::array<std::uint8_t, 32>;
using Totals = std::array<std::uint64_t, 9>;
static_assert(sizeof(Bytes) == sizeof(__m256i));
[[gnu::noinline]] std::int64_t reference(const Bytes &a, const Bytes &b) {
    std::int64_t sum = 0;
    for (unsigned j = 0; j < 32; ++j) {
        int weight = a[j];
        int activation = int(b[j]) - (b[j] < 128 ? 0 : 256);
        sum += weight * activation;
    }
    return sum;
}
[[gnu::noinline]] int pairs(const Bytes &a, const Bytes &b) {
    const auto x = _mm256_maddubs_epi16(std::bit_cast<__m256i>(a), std::bit_cast<__m256i>(b));
    int value = 0;
    for (auto p : std::bit_cast<std::array<std::int16_t, 16>>(x)) value += int(p);
    return value;
}
[[gnu::noinline]] int exact(const Bytes &a, const Bytes &b) {
    const int value = im524::dot32(std::bit_cast<__m256i>(a), std::bit_cast<__m256i>(b));
    if (reference(a, b) != value) std::abort();
    return value;
}
} // namespace

int main() {
    Totals counts{};
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
        Bytes a{}, b{};
        a.fill(i);
        b.fill(j);
        const int signed_b = (j < 128 ? j : j - 256);
        const int original = exact(a, b);
        if (original != i * signed_b * 32) return 1;
        counts[0]++;
        counts[1] += (original != pairs(a,b));
        if (i < 16 && original != pairs(a,b)) return 2;
        for (int k = 0; k < 32; ++k) {
            a[k] = std::uint8_t((i + 17 * k + j) & 255);
            b[k] = std::uint8_t((j + 37 * k - i) & 255);
            exact(a,b);
            counts[2]++;
        }
        Bytes upper{}, lower{}, normalized{};
        for (int k = 0; k < 32; ++k) {
            lower[k] = a[k] & 15;
            normalized[k] = a[k] >> 4;
            upper[k] = a[k] & 240;
        }
        if (exact(lower,b) != pairs(lower,b) || exact(normalized,b) != pairs(normalized,b)) return 3;
        const int high = exact(upper,b);
        if (high != 16 * exact(normalized,b)) return 4;
        counts[3] += (high != pairs(upper,b));
        counts[4]++;
    }
    Bytes a{}, b{};
    a.fill(240);
    b.fill(128);
    counts[5] = std::uint64_t(-exact(a,b));
    counts[6] = std::uint64_t(-pairs(a,b));
    b.fill(127);
    counts[7] = std::uint64_t(exact(a,b));
    counts[8] = std::uint64_t(pairs(a,b));
    if (std::fwrite(counts.data(), sizeof(counts), 1, stdout) != 1) return 5;
    return 0;
}
