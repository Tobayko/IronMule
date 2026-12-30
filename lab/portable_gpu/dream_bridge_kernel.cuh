// One warp for each (token, expert rank, row pair). A match can occur
// at ANY peer rank. The two owners split rows, never accumulation order.
struct target83 { int token, slot, row; };

__host__ __device__ static inline target83 writer83(int t, int s, int peer, int row, int i) {
    if (peer<0) return {t,s,row+i};
    return {i==0?t:1-t,i==0?s:peer,row+t};
}

template<bool up>
static __device__ __forceinline__ void lane83(const void *x,const void *gate,
    const block_q8_1 *y,int lane,int t,int slot,int e,int peer,int row,
    float (&a)[2],float (&g)[2]) {
    constexpr int n=up?8:2;
    const int first=up?t*64:(8*t+slot)*16;
    const int offset=e*4096+row*n;
    const int q=2*(lane%16);
    if (peer>=0) {
        const int second=up?(1-t)*64:(8*(1-t)+peer)*16;
        for (int k=lane/16;k<n;k+=2) {
            const int pos=offset+t*n+k;
            const auto *v=y+first+8*k;
            const auto *w=y+second+8*k;
            if constexpr(up) {
                dual4(x,v,w,pos,q,a);
                dual4(gate,v,w,pos,q,g);
            } else dual5(x,v,w,pos,q,a);
        }
    } else {
        for (int k=lane/16;k<n;k+=2) {
            const auto *v=y+first+8*k;
#pragma unroll
            for (int i=0;i<2;++i) {
                const int pos=offset+i*n+k;
                if constexpr(up) {
                    a[i]+=vec_dot_q4_K_q8_1(x,v,pos,q);
                    g[i]+=vec_dot_q4_K_q8_1(gate,v,pos,q);
                } else a[i]+=vec_dot_q5_K_q8_1(x,v,pos,q);
            }
        }
    }
}

template<bool up>
static __device__ __forceinline__ void store83(float *out,int t,int s,int peer,
        int row,int i,float a,float g) {
    const target83 dst=writer83(t,s,peer,row,i);
    if constexpr(up) a*=ggml_cuda_op_silu_single(g);
    out[(dst.token*8+dst.slot)*(up?512:2048)+dst.row]=a;
}

#if IM_DEVICE
template<bool up>
static __device__ __forceinline__ void pair83(const void *x,const void *gate,
        const block_q8_1 *y,const int *ids,float *out) {
    const int l=threadIdx.x,t=threadIdx.y,s=blockIdx.y,r=2*blockIdx.x;
    const int e=ids[t*256+s];
    const unsigned found=__ballot_sync(0xffffffffu,l<8 && ids[(1-t)*256+l]==e);
    const int peer=__ffs(found)-1;
    float a[2]={},g[2]={};
    lane83<up>(x,gate,y,l,t,s,e,peer,r,a,g);
#pragma unroll
    for(int i=0;i<2;++i){
        a[i]=warp_reduce_sum<32>(a[i]);
        if constexpr(up) g[i]=warp_reduce_sum<32>(g[i]);
    }
    if(l<2)store83<up>(out,t,s,peer,r,l,a[l],g[l]);
}
extern "C" __global__ void im_pair4(const void *x,const void *gate,
        const block_q8_1 *y,const int *ids,float *out) {
    pair83<true>(x,gate,y,ids,out);
}
extern "C" __global__ void im_pair5(const void *x,const block_q8_1 *y,const int *ids,float *out) {
    pair83<false>(x,nullptr,y,ids,out);
}
#else
#include <cmath>
#include <cstdlib>

static int peer83(const int *ids,int t,int e) {
    unsigned mask=0;
    for(int l=0;l<8;++l)if(ids[(1-t)*256+l]==e)mask|=1u<<l;
    if(mask&(mask-1))std::abort();
    return __builtin_ffs(mask)-1;
}

template<bool up>
static void host83(const void *x,const void *gate,const block_q8_1 *y,
        const int *ids,float *out,bool paired) {
    constexpr int rows=up?512:2048;
    unsigned char writes[2*8*rows]={};
    for(int t=0;t<2;t++)for(int s=0;s<8;s++){
        const int e=ids[t*256+s];
        const int peer=paired?peer83(ids,t,e):-1;
        for(int r=0;r<rows;r+=2) {
            float a[32][2]={},g[32][2]={};
            for(int l=0;l<32;++l)lane83<up>(x,gate,y,l,t,s,e,peer,r,a[l],g[l]);
            for(int d=16;d;d/=2)for(int l=0;l<32;++l)if(!(l&d)){
                for(int i=0;i<2;++i) {
                    a[l][i]=a[l^d][i]=a[l][i]+a[l^d][i];
                    g[l][i]=g[l^d][i]=g[l][i]+g[l^d][i];
                }
            }
            for(int i=0;i<2;++i) {
                target83 dst=writer83(t,s,peer,r,i);
                if(++writes[(dst.token*8+dst.slot)*rows+dst.row]!=1)std::abort();
                store83<up>(out,t,s,peer,r,i,a[i][i],g[i][i]);
            }
        }
    }
    for(auto count:writes)if(count!=1)std::abort();
}
static void quant83(const float *values,block_q8_1 *out) {
    for(int b=0;b<256;++b){
        const float *p=values+b*32;
        float max_abs=0;
        for(int i=0;i<32;++i)max_abs=std::fmax(max_abs,std::fabs(p[i]));
        const float scale=max_abs/127.0f;
        int sum=0;
        for(int i=0;i<32;++i){
            const int code=max_abs==0?0:int(std::round(p[i]/scale));
            if(code>127||code< -127)std::abort();
            out[b].qs[i]=int8_t(code);
            sum+=code;
        }
        out[b].ds={_Float16(scale),_Float16(scale*sum)};
    }
}
static void merge83(const float *in,const float *w,float *out) {
    for(int t=0;t<2;t++)for(int j=0;j<2048;j++){
        float result=in[t*8*2048+j]*w[t*8];
        for(int s=1;s<8;s++)result+=in[(t*8+s)*2048+j]*w[t*8+s];
        out[2048*t+j]=result;
    }
}
#endif
