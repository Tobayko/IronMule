"""Lower two row assignment algorithms, preserving the pinned arithmetic.

Both versions start with a distinct chunk on each worker. The dynamic
version then claims a unique chunk number with a relaxed atomic increment.
The existing entry barrier orders initialization and the exit barrier
publishes the results. Only the thread owning a chunk writes its rows.
The same numerical kernels are shared across all four scheduling variants.
"""

from ironmule._experience_store import sha

from . import dream_colpair_cpu as paired
from . import dream_ownership_ir as ir
from .dream_match import need

base = paired.base
one = paired.one


def lower(p):
    need(type(p) is ir.Program and p in ir.universe(), "unknown lowering")
    math = p.numerical
    header = "static NOINLINE void " + math.name + "("
    src = paired.emit(math)
    need(src.count(header) == 1, "ambiguous numerical driver")
    functions, body = src.split(header)
    body = "static NOINLINE void " + p.name + "(" + body
    body = one(
        body,
        f"cost.signature={ir.paired.signature(math)}LL;",
        f"cost.signature={ir.signature(p)}LL;",
    )
    advance = (
        "owner.next.fetch_add(1,std::memory_order_relaxed)" if p.pull else "chunk+2"
    )
    loop = f"""
    constexpr int stride={p.rows};
    static_assert(M%stride==0 && stride%4==0 && M/stride<=256 && M/stride>=2);
    for(int chunk=t;chunk<M/stride;chunk={advance}){{
        const int first_row=chunk*stride;
        for(int block=first_row;block<first_row+stride;block+=4){{"""
    body = one(body, "for(int block=t*(M/2);block<(t+1)*(M/2);block+=4){", loop)
    body = one(
        body,
        "cost.rows+=4;}}",
        """cost.rows+=4;}
        cost.done[chunk/32]|=int64_t(1)<<(chunk%32);
    }}""",
    )
    return functions, body


def module(index, programs):
    need(type(index) is int and index in (0, 1), "unknown projection")
    need(
        type(programs) is tuple
        and programs == ir.universe()
        and all(type(p) is ir.Program for p in programs),
        "wrong ownership programs",
    )
    stem, route = paired.module(index, ir.paired.universe())
    prefix = stem[: stem.index("static NOINLINE void ")]
    suffix = stem[stem.index("using Original=") :]
    prefix = one(prefix, "#include <bit>", "#include <bit>\n#include <atomic>")
    prefix = one(prefix, "signature,carry;", "signature,carry; int64_t done[8];")
    prefix += """
    struct alignas(64) Owner { std::atomic<int> next{2}; };
    static_assert(std::atomic<int>::is_always_lock_free);
    static Owner owner;
    static inline void start_claims(int t){
        if(t==0) owner.next.store(2,std::memory_order_relaxed);
    }
    """
    suffix = one(suffix, "s.arrive=mono();", "s.arrive=mono();start_claims(t);")
    route = one(route, "record.arrive=mono();", "record.arrive=mono();start_claims(t);")
    extra = ",".join("x.done[" + str(i) + "]" for i in range(8))
    suffix = one(suffix, "x.carry};", "x.carry," + extra + "};")
    suffix = one(suffix, "==15*sizeof(int64_t)", "==23*sizeof(int64_t)")
    suffix = one(suffix, "buf+=15;", "buf+=23;")
    suffix = one(suffix, "buf+t*15", "buf+t*23")
    kernels, drivers = {}, []
    for p in programs:
        p.count(ir.SHAPES[index][1])
        functions, body = lower(p)
        need(
            kernels.setdefault(p.numerical, functions) == functions,
            "different arithmetic",
        )
        drivers.append(body)
    need(
        len(kernels) == 2 and len(set(drivers)) == 8, "incomplete ownership experiment"
    )
    table = "static constexpr int N_PROGRAMS=8;\n"
    table += (
        "static constexpr auto programs=std::array{"
        + ",".join("&" + p.name for p in programs)
        + "};\n"
    )
    result = "\n".join((prefix, *kernels.values(), *drivers, table, suffix))
    need(
        result.count("fetch_add(") == 4
        and result.count("cost.done[") == 8
        and result.count("void ro_") == 8,
        "incorrect paths",
    )
    return result.replace("im_cross", "im_rows"), route.replace("im_cross", "im_rows")


def generate(raw, programs):
    need(type(raw) is bytes and sha(raw) == base.old.PIN, "unknown GGML source")
    parts = [module(k, programs) for k in range(len(ir.SHAPES))]
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = one(raw.decode(), anchor, "".join(s for s, _ in parts) + anchor)
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown Q8 activation")
    prefix, suffix = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in suffix[:215], "wrong specialization")
    code = "".join(s for _, s in parts)
    return (prefix + dispatch + suffix.replace(call, code + call, 1)).encode()
