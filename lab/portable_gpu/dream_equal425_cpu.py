"""Emit an isolated first-projection trial over the exact combined CPU parent."""

from dataclasses import asdict

from ironmule._experience_store import encode, sha

from . import dream_equal425_ir as ir
from .dream_match import need

joint = ir.joint
inject = ir.inject
DECL = r"""
struct alignas(64) Layout{
    int rows[MAX_N],dst[MAX_N],restore[MAX_N],first[MAX_N];
    int count,compares,path,copies;
    int64_t expand;
};
"""
STATE = r"""
static constexpr int DETAIL=8+2*MAX_N;
static constexpr int ARM_COUNT=8;
static_assert(steps.size()==ARM_COUNT);
static int requested=0,segments=0;
alignas(64) static Layout manifests[2];

static bool dimensions(int arm,int n,int groups){
    return arm>=0 && arm<=2*ARM_COUNT && n>=2 && n<=MAX_N &&
        (groups==1 || groups==2) && n%groups==0;
}
static void detail_out(const Layout &q,int64_t *p,int n,int arm,int groups){
    int64_t header[]={arm,groups,n,q.path,q.count,q.compares,q.copies,q.expand};
    static_assert(sizeof(header)==8*sizeof(int64_t));
    std::memcpy(p,header,sizeof(header));
    for(int i=0;i<MAX_N;++i){
        p[8+i]=i<n && q.count?q.first[i]:-1;
        p[8+MAX_N+i]=i<n && q.count?q.restore[i]:-1;
    }
}
static void equal_step(const block_q8_0 *a,const block_q8_0 *b,float *c,
                       int n,int t,int arm,int groups,Times &v,Layout &q){
    GGML_ASSERT(dimensions(arm,n,groups));
    if(!arm){
        step(a,b,c,n,t,3,v);
        q.path=v.fallback?-1:0;
        return;
    }
    v.arm=3;
    v.cpu0=clock_ns(CLOCK_THREAD_CPUTIME_ID);
    v.begin=mono();
    if(!supported(b,n)){
        v.fallback=1; v.prepared=mono(); q.path=-1;
        original(a,b,c,n,t,2);
    }else{
        steps[(arm-1)%ARM_COUNT](a,b,c,n,groups,t,v,q,arm>ARM_COUNT);
    }
    v.end=mono();
    v.cpu1=clock_ns(CLOCK_THREAD_CPUTIME_ID);
}
extern "C" int im_eq_size(){ return ARM_COUNT; }
extern "C" int im_eq_open(int arm,int n,int groups){
    if(requested || desired || !dimensions(arm,n,groups) || !im_dense_open(3,n))return 0;
    requested=arm+1; segments=groups;
    for(auto &m:manifests) m={};
    return 1;
}
extern "C" int im_eq_close(int64_t *clocks,int64_t *details){
    if(!requested || !desired || !clocks || !details) return -1;
    const int n=desired;
    if(im_dense_close(clocks)!=4) return -1;
    for(int t=0;t<2;++t) detail_out(manifests[t],details+t*DETAIL,n,requested-1,segments);
    requested=segments=0;
    return 4;
}
extern "C" int im_eq_synth(int kind,int n,int groups){
    if(desired || requested || kind<0 || kind>5 || !dimensions(0,n,groups))return -1;
    if(im_dense_synthetic(n,0)!=1) return -1;
    auto &v=frames[0];
    const int span=n/groups;
    for(int i=0;i<n;++i){
        auto *row=v.b.data()+i*K;
        if(i)std::memcpy(row,v.b.data(),K*sizeof(block_q8_0));
        // Identical leading bytes. Last byte, scale, equality and padding
        // supply independent cases for a deliberately colliding index.
        const int col=i%span;
        if(kind==1){
            row[K-1].qs[31]=int8_t(col%193-96);
            row[K-1].qs[30]=int8_t(col/193);
        }else if(kind==2){
            row[K-1].d=uint16_t(0x3400+(col<2?0:col%47));
        }else if(kind==3){
            row[K-1].qs[31]=int8_t(col%17);
        }else if(kind==4 && i==n-1){
            row[K-1].qs[31]=-128;
        }else if(kind==5){
            row[K-1].d=i%2?0x8000:0;
        }
    }
    // When row zero itself varies the previous loop may have copied it.
    // Read the complete resulting arrays back before accepting this fixture.
    original(v.a.data(),v.b.data(),v.gold.data(),n,0,1);
    return supported(v.b.data(),n)?1:0;
}
extern "C" int im_eq_probe(int index,int arm,int groups,int64_t *buf){
    if(desired || requested || !buf || index<0 || index>=ready) return -1;
    auto &v=frames[index];
    const int n=v.width;
    if(!dimensions(arm,n,groups))return -1;
    auto *c=probe_buffer+GUARD;
    for(int k=-GUARD;k<n*M+GUARD;++k)c[k]=std::bit_cast<float>(TAG);
    Times times[2]={};
    Layout info[2]={};
    #pragma omp parallel num_threads(2)
    {
        const int t=omp_get_thread_num();
        GGML_ASSERT(omp_get_num_threads()==2);
        auto &s=times[t];
        s.arrive=mono();
        #pragma omp barrier
        equal_step(v.a.data(),v.b.data(),c,n,t,arm,groups,s,info[t]);
        #pragma omp barrier
        for(int k=t*(n*M/2);k<(t+1)*(n*M/2);k++){
            ++s.checked;
            s.different+=std::bit_cast<uint32_t>(c[k])!=std::bit_cast<uint32_t>(v.gold[k]);
            s.nonfinite+=!std::isfinite(c[k]) || !std::isfinite(v.gold[k]);
        }
        copy_out(s,buf+t*13);
        detail_out(info[t],buf+26+t*DETAIL,n,arm,groups);
    }
    for(int k=0;k<GUARD;++k)
        if(std::bit_cast<uint32_t>(c[-1-k])!=TAG || std::bit_cast<uint32_t>(c[n*M+k])!=TAG) return -2;
    return n;
}
"""


def generate(unit, route):
    plans, _ = ir.search()
    need(
        type(unit) is bytes
        and sha(unit) == joint.DENSE
        and route["action"] == "isolate_first_projection"
        and route["adopt"] is route["g2"] is route["cross_request"] is False
        and encode(route["programs"]) == encode([asdict(p) for p in plans])
        and encode(route["control"]) == encode(asdict(ir.PARENT))
        and ir.dense.emit(ir.PARENT).encode() in unit,
        "untrusted integration",
    )
    compiled = "\n".join(ir.emit(p) for p in plans)
    table = (
        "static constexpr auto steps=std::array{"
        + ",".join("&" + p.name + "_go" for p in plans)
        + "};\n"
    )
    end = "} // namespace im_dense"
    text = inject(
        unit.decode(), end, DECL + compiled + "\n" + table + STATE + "\n" + end
    )
    old = "step(a,b,c,n,t,mode,record);"
    new = (
        """if(requested && j==0){
                    equal_step(a,b,c,n,t,requested-1,segments,record,manifests[t]);
                }else{"""
        + old
        + "}"
    )
    return inject(text, old, new).encode()


def compiler():
    # Keep the byte-reproduction tests for all three ancestors. New code
    # changes only one compilation unit before relinking the identical Q5 object.
    source = joint.PROGRAM
    final = "print(json.dumps(dict(doc,parent=parent,matrix=matrix,linked=link,object=sha((both/'changed.o').read_bytes()))))"
    anchor = "replace={'repack.cpp.o':base/'changed.o'}"
    source = inject(
        source,
        anchor,
        anchor
        + "\n            if kw['cwd']==base/'trial': replace['ggml-cpu.c.o']=base/'joint'/'changed.o'",
    )
    more = """paired={'checked':'aa4fd6ade44fbd1ddd792c20c723c98456108a49bf875b5c10b285f72ec82a4b','exact':'b2012bf1faf8c5e113c3e28154c8e195b6af86cbe5f080a339ae7755903dc27a'}
if doc['binary']!=paired['checked' if checked else 'exact']: raise ValueError('joint drift')
reference=dict(doc,parent=parent,matrix=matrix,linked=link,object=sha((both/'changed.o').read_bytes()))
link=[]
out=base/'trial'
out.mkdir(mode=0o700)
unit=(inputs/'equal.cpp').read_bytes()
matrix=_compile(native,build,out,'llamafile/sgemm.cpp',unit)
if link!=[reference['linked'][0],reference['object']] or matrix['binary']==reference['binary']: raise ValueError('lineage')
print(json.dumps(dict(matrix,reference=reference,linked=link,object=sha((out/'changed.o').read_bytes()))))"""
    return inject(source, final, more)
