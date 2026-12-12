// Device differential check. Build with the same math flags as ggml-cuda.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GGML_BACKEND_API
#define IRONMULE_ROTATION_STANDALONE
#include "rotation.cuh"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define CHECK(x) REQUIRE((x) == cudaSuccess)

template<typename T> T * allocate(int count) {
    T * p = nullptr;
    CHECK(cudaMalloc((void **)&p, count * sizeof(T)));
    CHECK(cudaMemset(p, 0x55, count * sizeof(T)));
    return p;
}

static float sign(int col) {
    unsigned h = (col + 1u) * 0x9e3779b9u;
    return (((h ^ (h >> 16)) * 0x85ebca6bu) >> 31) ? -1.f : 1.f;
}

// Construct each 128 x 128 matrix explicitly from parity. No butterflies or warp shuffles.
static void reference(const half * input, float * result) {
    for (int group = 0; group < 40; ++group) {
        const int base = (group / 8) * 1024 + (group % 8) * 32;
        float v[128];
        for (int j = 0; j < 128; ++j) {
            int k = base + (j / 32) * 256 + j % 32;
            v[j] = sign(k) * __half2float(input[k]);
        }
        for (int i = 0; i < 128; ++i) {
            float sum = 0;
            for (int j = 0; j < 128; ++j) sum += __builtin_parity(i & j) ? -v[j] : v[j];
            result[base + (i / 32) * 256 + i % 32] = sum;
        }
    }
}

// Independent dense parity matrix for each of the 25 groups of the down projection.
static void wide_reference(const half * input, float * result) {
    for (int base = 0; base < 25600; base += 1024) {
        float v[1024];
        for (int j = 0; j < 1024; ++j) v[j] = sign(base+j) * __half2float(input[base+j]);
        for (int i = 0; i < 1024; ++i) {
            float sum = 0;
            for (int j = 0; j < 1024; ++j) sum += __builtin_parity(i & j) ? -v[j] : v[j];
            result[base+i] = sum;
        }
    }
}

template<bool down>
static void check_projection(int rows, int n) {
    constexpr int k = down ? 25600 : 5120, guard = 256;
    REQUIRE(n % 256 == 0);
    std::vector<half> in(rows*k);
    std::vector<int8_t> out(rows*k + guard*2);
    std::vector<float> scales(rows + 2), expected(k);
    unsigned seed = 42;
    for (int r = 0; r < rows; ++r) for (int j = 0; j < k; ++j) {
        seed = 1664525u * seed + 1013904223u;
        float x = float(int(seed >> 22) - 512) / 32;
        if (r == 0) x = 0;
        if (r == 1) x = j == k-1 ? -65504.f : 0;
        if (r == 2) x = sign(j);
        if (r == 3) x = 0.00006103515625f;
        in[r*k+j] = __float2half(x);
    }
    half * a = allocate<half>(rows*k);
    int8_t * b = allocate<int8_t>(out.size());
    float * c = allocate<float>(scales.size());
    CHECK(cudaMemcpy(a, in.data(), in.size()*sizeof(half), cudaMemcpyHostToDevice));
    if (down) rotate_down<<<rows, 800>>>(a, b+guard, c+1);
    else rotate_rows<<<rows, 256>>>(a, b+guard, c+1);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out.data(), b, out.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(scales.data(), c, scales.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int j = 0; j < guard; ++j) REQUIRE(out[j] == 0x55 && out[guard+rows*k+j] == 0x55);
    unsigned left, right;
    std::memcpy(&left, scales.data(), 4); std::memcpy(&right, &scales.back(), 4);
    REQUIRE(left == 0x55555555u && right == left);
    for (int r = 0; r < rows; ++r) {
        if (down) wide_reference(in.data()+r*k, expected.data());
        else reference(in.data()+r*k, expected.data());
        float peak = 0;
        for (float v : expected) peak = std::max(peak, std::abs(v));
        float scale = peak / (std::sqrt(down ? 1024.f : 128.f) * 127);
        REQUIRE(std::abs(scales[r+1] - scale) <= 1e-6f * scale);
        for (int j = 0; j < k; ++j) {
            double q = peak ? 127.0 * expected[j] / peak : 0.0;
            REQUIRE(std::abs(q - out[guard+r*k+j]) <= 0.50003);
        }
    }
    // Include integer bit patterns that would be NaNs or subnormals as floats.
    std::vector<int> acc(n*rows);
    std::vector<float> w(n), y(n*rows);
    for (int j = 0; j < n; ++j) w[j] = (j%17 + 1) / 37.f;
    for (int i = 0; i < n*rows; ++i) acc[i] = i%2 ? -i : i;
    float * dst = allocate<float>(n*rows), * ws = allocate<float>(n);
    CHECK(cudaMemcpy(ws, w.data(), n*sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dst, acc.data(), acc.size()*sizeof(int), cudaMemcpyHostToDevice));
    rotation_out<<<dim3(n/256,rows),256>>>(dst,ws,c+1,n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(y.data(), dst, y.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n*rows; ++i) {
        const float ref = float(acc[i]) * (w[i%n] * scales[i/n+1]);
        REQUIRE(y[i] == ref);
    }
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c)); CHECK(cudaFree(dst)); CHECK(cudaFree(ws));
    printf("passed %d input coefficients, %d accumulators, both guards\n", rows*k, rows*n);
}

int main() {
    check_projection<false>(129, 25600);
    check_projection<false>(19, 8192);
    check_projection<true>(9, 5120);
}
