"""Dense Q8_0 geometry, guarded fallback and lane arithmetic. CPU checks only."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lab.portable_gpu import profile_dense as dense


@pytest.fixture(scope="module")
def stock():
    root = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not root:
        pytest.skip("pinned llama.cpp source required")
    return (Path(root) / "ggml/src/ggml-cuda/mmvq.cu").read_bytes()


def test_only_the_two_bounded_modes_and_pinned_source_are_allowed(stock):
    assert dense.generate(stock, "stock") == dense.generate(stock, "stock", dispatch=True) == stock
    for mode in ("", "warp-owner ", "aligned", False, 2, None, "share-first-k"):
        with pytest.raises(ValueError):
            dense.generate(stock, mode)
    for mode in ("stock", "warp-owner", "aligned-pair"):
        with pytest.raises(ValueError):
            dense.generate(stock + b"\n", mode)
        with pytest.raises(ValueError):
            dense.generate(stock, mode, dispatch=1)


def _kernel(stock, mode):
    source = dense.generate(stock, mode).decode()
    before, rest = stock.decode().split(dense.BOUNDARY)
    kernel = source[len(before):source.index(dense.BOUNDARY)]
    assert source == before + kernel + dense.BOUNDARY + rest
    return kernel


@pytest.mark.parametrize("mode", dense.MODES)
def test_preserves_stock_device_definitions_and_all_fallthroughs(stock, mode):
    kernel = _kernel(stock, mode)
    assert kernel.count("void im_dense_mmvq(") == 1
    assert kernel.count("__syncthreads();") == 1
    assert kernel.count("warp_reduce_sum<32>") == 1
    guard = dense.generate(stock, mode, dispatch=True).decode()
    assert guard.count(dense._GUARD) == 3
    assert guard.replace(dense._GUARD, "").replace(kernel, "").encode() == stock
    for n in (2, 3, 4):
        case = guard.split(f"constexpr int c_ncols_dst = {n};")[1].split("} break;", 1)[0]
        assert case.count(dense._GUARD) == 1
        assert case.index(dense._GUARD) < case.index("mul_mat_vec_q_switch_fusion<type")


def _run_host(tmp_path, source):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++17 host compiler")
    path = tmp_path / "host.cpp"
    path.write_text(source)
    binary = tmp_path / "host"
    subprocess.run([compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", "-ffp-contract=off",
                    path, "-o", binary], check=True, timeout=30)
    subprocess.run([binary], check=True, timeout=20)


def test_compile_native_guard_and_reject_every_incompatible_argument(tmp_path):
    predicate = dense._GUARD.split("const ggml_cuda_kernel_launch_params", 1)[0]
    _run_host(tmp_path, r"""
#include <cassert>
#include <cstdint>
#include <utility>
struct D { int x,y,z; };
constexpr int GGML_TYPE_Q8_0=8;
int cc=860,warp_size=32,ids=0,ids_stride=0;
struct { int x_bias,gate,gate_bias,x_scale,gate_scale,shared_up,shared_gate,shared_dst; } fusion={};
alignas(16) char memory[48];
const char * vx=memory, * vy=memory+16, * dst=memory+32;
int ncols_x=2048,nrows_x=8192,ncols_dst=2;
int nchannels_x=1,nchannels_y=1,nchannels_dst=1,nsamples_x=1,nsamples_dst=1;
int stride_row_x=64,stride_col_y=64,stride_col_dst=8192;
int stride_channel_x=64*8192,stride_sample_x=64*8192;
int stride_channel_y,stride_sample_y,stride_channel_dst,stride_sample_dst;
std::pair<D,D> dims={{4096,1,1},{32,4,1}};
template<int type, int c_ncols_dst> bool eligible() {
""" + predicate + r"""
    return true;
    }
  }
  return false;
}
template<int N> void exercise() {
    ncols_dst=N;
    stride_channel_y=stride_sample_y=64*N;
    stride_channel_dst=stride_sample_dst=8192*N;
    auto ok=eligible<8,N>;
    assert(ok() && !(eligible<12,N>()));
    for (auto v : {&cc,&warp_size,&ids,&ids_stride,&fusion.x_bias,&fusion.gate,&fusion.gate_bias,
                   &fusion.x_scale,&fusion.gate_scale,&fusion.shared_up,&fusion.shared_gate,&fusion.shared_dst,
                   &ncols_x,&nrows_x,&ncols_dst,&nchannels_x,&nchannels_y,&nchannels_dst,&nsamples_x,&nsamples_dst,
                   &stride_row_x,&stride_col_y,&stride_col_dst,&stride_channel_x,&stride_sample_x,&stride_channel_y,
                   &stride_sample_y,&stride_channel_dst,&stride_sample_dst,&dims.first.x,&dims.first.y,&dims.first.z,
                   &dims.second.x,&dims.second.y,&dims.second.z}) {
        ++*v; assert(!ok()); --*v;
    }
    for (auto v : {&vx,&vy,&dst}) {
        const auto old=*v;
        *v=old+2; assert(!ok());
        *v=nullptr; assert(!ok());
        *v=old;
    }
    assert(ok());
}
int main() { exercise<2>(); exercise<3>(); exercise<4>(); }
""")


@pytest.mark.parametrize("mode", dense.MODES)
def test_actual_emitted_indices_and_order_before_warp_sum(stock, tmp_path, mode):
    """Two deterministic passes model the CTA barrier. No hardware simulation claims.

    The reference decodes each signed byte independently. Varying scale tags make
    reordered float additions visible. A tagged warp callback validates all 32
    partial sums before returning a distinct marker to check writeback addresses.
    """
    _run_host(tmp_path, "#define OWNERS " + str(int(mode == "warp-owner")) + "\n" + r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#define __launch_bounds__(...)
#define __global__
#define __shared__ static
#define GGML_CUDA_RESTRICT
#define __syncthreads() if (!consume) return
struct uint3 { uint32_t x,y,z; } blockIdx,threadIdx;
struct ggml_cuda_mm_fusion_args_device {};
constexpr int QK8_0=32,QK8_1=32,QI8_0=8,VDR_Q8_0_Q8_1_MMVQ=2;
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct block_q8_1 { uint32_t ds; int8_t qs[32]; };
uint16_t __low2half(uint32_t x) { return x & 65535; }
void ggml_cuda_pdl_sync() {}
int get_int_b4(const int8_t *p, int i) { int r; std::memcpy(&r,p+4*i,4); return r; }
float scale(uint16_t t) { return std::ldexp(float(1+(t%999)), int(t>>12)-18); }
template<class T, int count>
float vec_dot_q8_0_q8_1_impl(const int *x,const int *y,uint16_t dx,uint16_t dy) {
    static_assert(count==2);
    int s=0;
    for (int w=0;w<2;++w) for (int b=0;b<4;++b)
        s+=int8_t(uint32_t(x[w])>>(8*b))*int8_t(uint32_t(y[w])>>(8*b));
    return scale(dx)*scale(dy)*s;
}
float vec_dot_q8_0_q8_1(const block_q8_0 *x,const block_q8_1 *y,int k,int iq) {
    int a[2],b[2];
    std::memcpy(a,x[k].qs+4*iq,8);
    std::memcpy(b,y->qs+4*iq,8);
    return vec_dot_q8_0_q8_1_impl<float,2>(a,b,x[k].d,y->ds);
}
bool consume;
int next_out,cols,hits[8][32];
float partial[8][32];
template<int W> float warp_reduce_sum(float v) {
    static_assert(W==32);
    const int o=next_out,lane=threadIdx.x;
    assert(o<2*cols && !hits[o][lane]++);
    assert(std::memcmp(&v,&partial[o][lane],4)==0);
    next_out += OWNERS ? 4 : 1;
    return float((o/2)*8192 + blockIdx.x*2 + (o%2) + 1);
}
""" + _kernel(stock, mode) + r"""
template<int N> void exercise() {
    cols=N;
    std::mt19937 rng(914+N);
    std::vector<block_q8_0> x(64*8192);
    std::vector<block_q8_1> y(64*N);
    std::vector<float> z(8192*N,-1);
    for (auto & b:y) { b.ds=rng(); for (auto & q:b.qs) q=int8_t(rng()); }
    for (unsigned block : {0u,1u,2047u,4094u,4095u}) {
        blockIdx={block,0,0};
        std::memset(hits,0,sizeof(hits));
        for (int r=0;r<128;++r) {
            auto & b=x.at(block*128+r);
            b.d=rng();
            for(auto & q:b.qs) q=int8_t(rng());
        }
        for (int o=0;o<2*N;++o) for (int lane=0;lane<32;++lane) {
            float total=0;
            for (int w=0;w<4;++w) {
                float sub=0;
                for (int k=w*8+lane/4;k<64;k+=32) {
                    const auto & a=x.at((2*block+o%2)*64+k);
                    const auto & b=y.at((o/2)*64+k);
                    int s=0;
                    for (int i=0;i<8;++i) {
                        const int pos=(lane%4)*8+i;
                        s+=a.qs[pos]*b.qs[pos];
                    }
                    sub+=scale(a.d)*scale(b.ds)*s;
                }
                total=w==0 ? sub : total+sub;
            }
            partial[o][lane]=total;
        }
        for (int phase=0;phase<2;++phase) for (unsigned w=0;w<4;++w) for (unsigned l=0;l<32;++l) {
            consume=phase;
            threadIdx={l,w,0};
            next_out=OWNERS ? w : 0;
            im_dense_mmvq<N>(x.data(),y.data(),nullptr,{},z.data(),2048,{},64,64,8192,{},64*8192,64*N,
                            8192*N,{},64*8192,64*N,8192*N,0);
        }
        for (int o=0;o<2*N;++o) {
            for (int count:hits[o]) assert(count==1);
            const int pos=(o/2)*8192+2*block+o%2;
            assert(z.at(pos)==pos+1);
            z[pos]=-1;
        }
        for (auto f:z) assert(f==-1);
    }
}
int main() { exercise<2>(); exercise<3>(); exercise<4>(); }
""")
