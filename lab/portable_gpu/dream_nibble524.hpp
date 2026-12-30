// Exact unsigned A by signed B reference for the isolated SM86 reader.
// Widen before combining neighboring products. A high nibble can be 240.
#pragma once
#include <cstdint>
#include <immintrin.h>

namespace im524 {
inline std::int32_t dot32(__m256i a, __m256i b) {
    auto pairs = [](__m128i x, __m128i y) {
        return _mm256_madd_epi16(_mm256_cvtepu8_epi16(x), _mm256_cvtepi8_epi16(y));
    };
    const __m256i lo = pairs(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
    const __m256i hi = pairs(_mm256_extracti128_si256(a, 1), _mm256_extracti128_si256(b, 1));
    const __m256i partial = _mm256_add_epi32(lo, hi);
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(partial),
                                 _mm256_extracti128_si256(partial, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}
} // namespace im524
