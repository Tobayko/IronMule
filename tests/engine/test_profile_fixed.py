"""CPU checks for the fixed-shape CUDA generator. No GPU or timing claims."""

import shutil
import subprocess

import pytest
import test_layout_codegen as layout_tests

from lab.portable_gpu import layout_lab, profile_fixed, profile_panel

original = layout_tests.original


def test_native_template_unchanged_and_first_k_barrier_precedes_writeback(original):
    stock = original[0][layout_lab.TARGET]
    with pytest.raises(ValueError):
        profile_fixed.generate(stock + b" ")
    source = profile_fixed.generate(stock).decode()
    kernel, launch = profile_fixed._KERNEL, profile_fixed._launch()
    assert source.count(kernel) == source.count(launch) == 1
    assert source.replace(kernel, "").replace(launch, "").encode() == stock
    assert "__syncthreads" not in kernel and "for (" not in kernel
    helper = source.split("void mul_mat_q_process_tile(", 1)[1].split("// The mul_mat_q kernel", 1)[0]
    assert "int * tile_y = data_mul_mat_q + J;" in helper
    assert helper.index("for (int kb0") < helper.index("__syncthreads()") < helper.index("write_back(sum, ids_dst")
    assert "live, 0, row_stride" in kernel and "row_stride == 8" in kernel


def test_worker_changes_only_the_required_graph_symbol():
    stock = profile_panel.worker()
    assert profile_fixed.worker() == stock
    original_symbol = b"mul_mat_q<GGML_TYPE_Q4_K, 8, false, GGML_PREC_Q8, true, false>"
    assert stock.count(original_symbol) == 1
    assert profile_fixed.worker("fixed-k") == stock.replace(original_symbol, b"im_fixed_mmq<8>")
    for mode in ("direct-writeback", "share-first-k", "tails-2", "fixed-k ", None):
        with pytest.raises(ValueError):
            profile_fixed.worker(mode)


def test_only_one_new_compiled_device_section_is_accepted():
    control = {"routed": "normal", "other": "untouched"}
    good = {**control, profile_fixed.SYMBOL: "fixed"}
    assert profile_fixed._target(good, control) == "fixed"
    for changed in (
        control,
        dict(control, unexpected="fixed"),
        dict(good, routed="overwritten"),
        dict(good, other="overwritten"),
        dict(good, extra="unknown"),
        {profile_fixed.SYMBOL: "fixed"},
        {**control, profile_fixed.SYMBOL: "normal"},
    ):
        with pytest.raises(ValueError):
            profile_fixed._target(changed, control)


def test_emitted_kernel_assigns_every_live_row_and_ignores_empty_descriptors(tmp_path):
    """Run the actual index math as C++, substituting a checked callback for the dot products."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host compiler")
    source = """
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __launch_bounds__(...)
#define __global__
#define __shared__
#define __CUDA_ARCH__ 860
constexpr int QK_K=256, GGML_TYPE_Q4_K=12, GGML_PREC_Q8=30;
using ggml_glu_op=int;
struct block_q8_1_mmq { int words[36]; };
struct ggml_cuda_mm_id_tile_spec { int expert, col_low, col_high, padding; };
struct { unsigned x, y; } blockIdx, threadIdx;
int im_dst[8], calls, slots;
int rhs[36 * 8 * 110];
float output[512];
ggml_cuda_mm_id_tile_spec current;
template<int type, int J, bool fallback, bool fixup, int precision, bool fused>
void mul_mat_q_process_tile(const char*, const char*, int x, const int* y, const int* ids,
        float *dst, float*, float*, int op, float limit, float*, float*, int sx, int n,
        int sd, int max_i, int live, int k0, int k1) {
    static_assert(type==12 && J==8 && !fallback && !fixup && precision==30 && fused);
    const int row = blockIdx.y * 64;
    assert(live>0 && live<=8 && live==current.col_high-current.col_low);
    assert(sx==8 && n==slots && sd==512 && max_i==511-row && k0==0 && k1==8);
    assert(x==current.expert*4096 + row*8 && y==rhs + 36*current.col_low);
    assert(dst==output + row && ids==im_dst && op==4 && limit==7.f);
    ++calls;
}
""" + profile_fixed._KERNEL + """
int main() {
    unsigned n;
    int widths[9]={};
    while (std::fread(&n,4,1,stdin)==1) {
        slots=n*8;
        std::vector<int> ids(slots+7, -99);
        std::vector<ggml_cuda_mm_id_tile_spec> table(n+256);
        for (int trial=0; trial<3; trial++) {
            for(int j=0;j<slots;j++) ids[j]=(37*j+97*trial)%slots;
            assert(std::fread(table.data(),sizeof(table[0]),table.size(),stdin)==table.size());
            std::vector<int> hits(slots);
            for(unsigned x=0;x<table.size();++x) for(unsigned y=0;y<8;++y) {
                blockIdx={x,y};
                current=table[x];
                int live=current.col_high-current.col_low;
                ++widths[live];
                calls=0;
                std::fill_n(im_dst,8,-1);
                for(unsigned warp=0;warp<8;warp++) for(unsigned lane=0;lane<32;lane++) {
                    threadIdx={lane,warp};
                    im_fixed_mmq<8>(nullptr,nullptr,rhs,live ? ids.data() : nullptr,
                                    table.data(),output,slots,4,7.f);
                }
                assert(calls==(live ? 256 : 0));
                for(int i=0;i<8;i++){
                    if (i>=live) { assert(im_dst[i]==-1); continue; }
                    assert(im_dst[i]==ids[current.col_low+i]);
                    int &mask=hits.at(im_dst[i]);
                    assert(!(mask & (1<<y)));
                    mask|=1<<y;
                }
            }
            for (int mask:hits) assert(mask==255);
        }
    }
    for(int count:widths) assert(count>0);
}
"""
    path = tmp_path / "indices.cpp"
    path.write_text(source)
    binary = tmp_path / "indices"
    subprocess.run([compiler, "-std=c++17", "-O2", path, "-o", binary], check=True, timeout=30)
    frames = b"".join(profile_panel.payload(n) for n in profile_panel.LENGTHS)
    subprocess.run([binary], input=frames, check=True, timeout=15)
