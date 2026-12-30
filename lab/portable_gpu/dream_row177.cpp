// CPU-only diagnostic. Fresh GGML graph for each intervention. No model or clock.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <source_location>
#include <vector>

namespace {
void require(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "invalid graph at line %u\n", at.line());
        std::exit(2);
    }
}
uint16_t read16(FILE *f) {
    uint16_t x;
    require(std::fread(&x, sizeof x, 1, f) == 1);
    return x;
}
template<class T> void send(T v) {
    require(std::fwrite(&v, sizeof v, 1, stdout) == 1);
}
template<class T> T integer(float value) {
    require(std::isfinite(value) && value >= 0 &&
            double(value) <= double(std::numeric_limits<T>::max()) && std::trunc(value) == value);
    return T(value);
}

using Tensor = ggml_tensor *;
template<class T> T &at(Tensor t, int i, int j=0, int k=0) {
    require(sizeof(T) == t->nb[0] && i >= 0 && i < t->ne[0] && j >= 0 &&
            j < t->ne[1] && k >= 0 && k < t->ne[2] &&
            t->type == (std::is_same_v<T, float> ? GGML_TYPE_F32 : GGML_TYPE_I32));
    return *reinterpret_cast<T *>(static_cast<uint8_t *>(t->data)+i*t->nb[0]+j*t->nb[1]+k*t->nb[2]);
}

struct Weights {
    Tensor emb, router, up, gate, down;
    explicit Weights(ggml_context *c) {
        emb = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, 512);
        router = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, 256);
        up = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 2, 256);
        gate = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 2, 256);
        down = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2, 2, 256);
        ggml_set_zero(emb);
        ggml_set_zero(down);
        for (int t = 0; t < 512; ++t) {
            at<float>(emb,t,t) = 7.5f;
            // Each token has a strict ordering. Different permutations above 255.
            for (int rank = 0; rank < 256; ++rank) {
                int e = (37*t + rank*(t < 256 ? 1 : 3)) % 256;
                at<float>(router,t,e) = float(256-rank)/256;
                at<float>(up,t,0,e) = float(t+1);
                at<float>(up,t,1,e) = float(e+1);
                at<float>(gate,t,0,e) = float(e+1);
                at<float>(gate,t,1,e) = 1.f;
            }
        }
        for (int e = 0; e < 256; ++e) {
            at<float>(down,0,0,e) = 1.f;
            at<float>(down,1,1,e) = float(e+1);
        }
    }
};

void step(FILE *in, const Weights &w, std::vector<uint8_t> &arena) {
    uint16_t serial = read16(in), arm = read16(in), n = read16(in), selected = read16(in);
    require(serial < 847 && arm <= 6 && n && n <= 512 && selected && selected <= n);
    require(arm < 2 || (n == 110 && selected == 2));
    auto *ctx = ggml_init({arena.size(),arena.data(),false});
    require(ctx);
    auto vector = [&](int len){ return ggml_new_tensor_1d(ctx,GGML_TYPE_I32,len); };
    auto tokens = vector(n), crop = vector(selected), perm = vector(n);
    std::array<bool,512> seen{};
    for (int j=0; j<n; ++j) {
        auto tag=read16(in);
        require(tag<512 && !seen[tag]);
        seen[tag]=true;
        at<int32_t>(tokens,j)=tag;
        at<int32_t>(perm,j)=arm==6 ? j/2+55*(j%2) : j;
    }
    for (int j=0; j<selected; ++j) {
        auto row=read16(in);
        require(row<n && (!j || at<int32_t>(crop,j-1)<row));
        at<int32_t>(crop,j)=row;
    }
    if (arm>=2 && arm<=5) {
        int i=arm==2 ? 0 : 54;
        std::swap(at<int32_t>(perm,i),at<int32_t>(perm,i+1));
    }
    const int m=arm==1 ? selected : n;
    auto x=ggml_get_rows(ctx,w.emb,tokens);
    if (arm==1) x=ggml_get_rows(ctx,x,crop);
    if (arm==2 || arm==3 || arm==6) x=ggml_get_rows(ctx,x,perm);
    auto norm=ggml_rms_norm(ctx,x,287.f/2048.f);
    auto logits=ggml_mul_mat(ctx,w.router,norm);
    auto prob=ggml_soft_max(ctx,logits);
    auto route=arm==5 ? ggml_get_rows(ctx,prob,perm) : prob;
    auto ids=ggml_argsort_top_k(ctx,route,8);
    auto dest=arm==4 ? ggml_argsort_top_k(ctx,ggml_get_rows(ctx,prob,perm),8) : ids;
    auto input=ggml_reshape_3d(ctx,norm,512,1,m);
    auto up=ggml_mul_mat_id(ctx,w.up,input,ids);
    auto gate=ggml_mul_mat_id(ctx,w.gate,input,ids);
    // Linear combiner for independent exact readout, deliberately no activation.
    auto down=ggml_mul_mat_id(ctx,w.down,ggml_add(ctx,up,gate),dest);
    require(up->src[2]==ids && gate->src[2]==ids && down->src[2]==dest);
    for (Tensor t:{ids,dest}) {
        require(t->ne[0]==8 && t->ne[1]==m && t->nb[1]==256*sizeof(int32_t));
    }
    for (Tensor t:{up,gate,down}) {
        require(t->ne[0]==2 && t->ne[1]==8 && t->ne[2]==m);
        ggml_set_f32(t,std::numeric_limits<float>::quiet_NaN());
    }
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,down);
    require(ggml_graph_compute_with_ctx(ctx,graph,1)==GGML_STATUS_SUCCESS);
    send(serial);send(arm);send(uint16_t(m));
    for (int j=0; j<m; ++j) {
        double sum=0;
        for (int e=0; e<256; ++e) {
            float v=at<float>(prob,e,j);
            require(std::isfinite(v) && v>0);
            sum+=v;
        }
        require(std::abs(sum-1.)<1e-5);
        for (int rank=0; rank<8; ++rank) {
            int e=at<int32_t>(ids,rank,j), d=at<int32_t>(dest,rank,j);
            require(0<=e && e<256 && 0<=d && d<256);
            send(uint8_t(e));send(uint8_t(d));
            for (Tensor t:{up,gate}) {
                send(integer<uint16_t>(at<float>(t,0,rank,j)));
                send(integer<uint16_t>(at<float>(t,1,rank,j)));
            }
            send(integer<uint16_t>(at<float>(down,0,rank,j)));
            send(integer<uint32_t>(at<float>(down,1,rank,j)));
        }
    }
    ggml_free(ctx);
}
}

int main() {
    static_assert(std::endian::native==std::endian::little);
    FILE *in=std::fopen("/schedule","rb");
    require(in && read16(in)==0xC177 && read16(in)==1026);
    ggml_cpu_init();
    auto *ctx=ggml_init({8u<<20,nullptr,false});
    require(ctx);
    Weights weights(ctx);
    std::vector<uint8_t> arena(24u<<20);
    for (int i=0; i<1026; ++i) step(in,weights,arena);
    require(std::fgetc(in)==EOF && std::feof(in) && !std::ferror(in) && std::fclose(in)==0);
    ggml_free(ctx);
    return std::fflush(stdout)!=0;
}
