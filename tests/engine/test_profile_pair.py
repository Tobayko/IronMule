"""Offline J16 shape isolation and combined CUDA header tests."""
import shutil
import subprocess

import pytest
import test_layout_codegen as layout_tests

from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab, profile_binding, profile_fixed, profile_pair

original = layout_tests.original


def test_only_the_expected_j16_node_is_measured():
    source = layout_lab._service_workers()["stock"]
    anchor = b"    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));"
    assert source.count(anchor) == 1
    control = b"mul_mat_q<GGML_TYPE_Q4_K, 16, false, GGML_PREC_Q8, true, false>"
    assert profile_pair.worker() == source.replace(
        anchor, anchor + b"\n    require(params.func == (void *) " + control + b");"
    )
    assert profile_pair.worker("fixed-pair") == profile_pair.worker().replace(control, b"im_fixed_mmq<16>")
    for invalid in ("fixed-k", "direct-writeback", "share-first-k", "fixed-pair ", None):
        with pytest.raises(ValueError):
            profile_pair.worker(invalid)


def test_combined_header_pins_both_dispatches_and_keeps_original_fallback(original):
    stock = original[0][layout_lab.TARGET]
    paired = profile_pair.generate(stock)
    mixed = profile_fixed.generate(stock)
    combined = profile_pair.combined(stock)
    assert sha(paired) == profile_pair.HEADER
    assert sha(mixed) == profile_pair.MIXED_HEADER
    assert sha(combined) == profile_binding.HEADER
    for header in (stock + b" ", paired, mixed, combined):
        with pytest.raises(ValueError):
            profile_pair.combined(header)
        with pytest.raises(ValueError):
            profile_pair.generate(header)
    for branch in (profile_fixed._launch(), profile_pair._launch()):
        assert combined.count(branch.encode()) == 1
    begin = combined.index(b"template<int J>\n__launch_bounds__(256, 1)\nstatic __global__ void im_fixed_mmq(")
    end = combined.index(b"struct mmq_args {", begin)
    remaining = combined[:begin] + combined[end:]
    assert remaining.replace((profile_fixed._launch() + profile_pair._launch()).encode(), b"") == stock


def test_missing_or_changed_cubin_section_rejected_for_each_build():
    stock = {"routed": "stock", "other": "untouched"}
    pair = {**stock, profile_pair.SYMBOL: "pair"}
    both = {**pair, profile_fixed.SYMBOL: "mixed"}
    assert profile_pair._verify(pair, stock) == "pair"
    assert profile_pair._verify(both, stock, combined=True) == "pair"
    with pytest.raises(ValueError):
        profile_pair._verify(both, stock)
    for bad in (
        stock, pair, {**stock, profile_fixed.SYMBOL: "mixed"},
        dict(both, other="altered"), dict(both, routed="overwritten"), dict(both, extra="other"),
        {**both, profile_pair.SYMBOL: "mixed"}, {**both, profile_fixed.SYMBOL: "stock"},
    ):
        with pytest.raises(ValueError):
            profile_pair._verify(bad, stock, combined=True)


def test_every_live_width_in_the_combined_kernel(tmp_path, original):
    """Compile the emitted addressing logic using a callback for the native dot products."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host compiler required")
    header = profile_pair.combined(original[0][layout_lab.TARGET]).decode()
    start = header.index("template<int J>\n__launch_bounds__(256, 1)\nstatic __global__ void im_fixed_mmq(")
    kernel = header[start:header.index("struct mmq_args {", start)]
    source = """
#include <algorithm>
#include <cassert>
#include <cstdint>
#define __launch_bounds__(...)
#define __global__
#define __shared__
#define __CUDA_ARCH__ 860
constexpr int QK_K=256, GGML_TYPE_Q4_K=12, GGML_PREC_Q8=30;
using ggml_glu_op=int;
struct block_q8_1_mmq { int words[36]; };
struct ggml_cuda_mm_id_tile_spec { int expert, col_low, col_high, padding; };
struct { unsigned x, y; } blockIdx, threadIdx;
int im_dst[16], calls, slots, live;
int rhs[36 * 2384];
float output[512];
template<int type, int J, bool fallback, bool fixup, int precision, bool fused>
void mul_mat_q_process_tile(const char*, const char*, int x, const int* y, const int* ids,
        float *dst, float*, float*, int op, float limit, float*, float*, int sx, int n,
        int sd, int max_i, int width, int k0, int k1) {
    static_assert(type==12 && (J==16 || J==8) && !fallback && !fixup && precision==30 && fused);
    const int row = blockIdx.y * 64;
    assert(live>0 && live<=J && width==live);
    assert(sx==8 && n==slots && sd==512 && max_i==511-row && k0==0 && k1==8);
    assert(x==255*4096 + row*8 && y==rhs + 36*(slots-live));
    assert(dst==output + row && ids==im_dst && op==4 && limit==7.f);
    ++calls;
}
""" + kernel + """
template<int J> void check(int n) {
    int ids[2384+15];
    ggml_cuda_mm_id_tile_spec table[405]={};
    slots=n*8;
    for(int j=0;j<slots+15;j++) ids[j]=j<slots ? (37*j+97)%slots : -2;
    const unsigned last=slots/J+255;
    for(live=0;live<=J;live++) for(unsigned row=0;row<8;row++) {
        table[last]={255,slots-live,slots,0};
        calls=0;
        blockIdx={last,row};
        std::fill_n(im_dst,16,-1);
        for(unsigned warp=0;warp<8;warp++) for(unsigned lane=0;lane<32;lane++) {
            threadIdx={lane,warp};
            im_fixed_mmq<J>(nullptr,nullptr,rhs,live ? ids : nullptr,table,output,slots,4,7.f);
        }
        assert(calls==(live ? 256 : 0));
        for(int i=0;i<16;i++) assert(im_dst[i]==(i<live ? ids[slots-live+i] : -1));
    }
}
int main(){
    for(int n:{26,27,30,31,35,52,55,60,62,110}) check<8>(n);
    check<16>(298);
}
"""
    src = tmp_path / "indices.cpp"
    src.write_text(source)
    binary = tmp_path / "indices"
    subprocess.run([compiler, "-std=c++17", "-O2", src, "-o", binary], check=True, timeout=30)
    subprocess.run([binary], check=True, timeout=10)
