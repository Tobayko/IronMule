"""Generate bounded AVX-512 variants for a repeated measured CPU bottleneck."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_native_cpu as build
from . import dream_native_profile as trace

need = build.need
UNIT = "arch/x86/repack.cpp"
PIN = "c69735f83caf854172cac78eed2cbc022ef81c077e5f6aca55a49d3404a02331"
NAME = "ggml_gemm_q4_K_8x8_q8_K"
WIDTHS = (4, 8, 12)
SHAPES = (26, 55)


def diagnose(profile):
    rows = profile["rows"]
    need([r["size"] for r in rows] == [55, 26, 149, 149, 26, 55], "crossed profile")
    stats = []
    for i, r in enumerate(rows):
        total = Counter()
        shapes = Counter()
        for op, kind, k, m, n, fused, count, ns in r["nodes"]:
            need(all(type(v) is int and v > 0 for v in (count, ns)), "timers")
            total[op, kind] += ns
            if (op, kind, n, fused) == ("MUL_MAT", "q4_K", r["size"], 0):
                shapes[k, m] += ns
        ref = rows[-i - 1]
        need(
            r["pick"] == ref["pick"]
            and r["prompt"] == ref["prompt"]
            and 0.90 * r["elapsed_ns"] <= sum(total.values()) <= r["elapsed_ns"],
            "coverage or input",
        )
        need(
            total.most_common(1)[0][0] == ("MUL_MAT", "q4_K")
            and shapes.most_common(1)[0][0] == (1024, 3584),
            "unsupported hotspot",
        )
        stats.append(
            {
                "size": r["size"],
                "coverage": sum(total.values()) / r["elapsed_ns"],
                "q4_share": total["MUL_MAT", "q4_K"] / r["elapsed_ns"],
                "target_share": shapes[1024, 3584] / r["elapsed_ns"],
            }
        )
    return {
        "stats": stats,
        "profile": sha(encode(profile)),
        "k": 1024,
        "m": 3584,
        "shapes": list(SHAPES),
        "treatments": list(WIDTHS),
        "hold_control": 149,
        "median_share": median(r["target_share"] for r in stats if r["size"] in SHAPES),
        **trace.DENY,
    }


def generate(raw, profile):
    """Reuse the pinned arithmetic, changing only the number of row accumulators."""
    plan = diagnose(profile)
    need(sha(raw) == PIN, "native source")
    text = raw.decode()
    start = "void " + NAME + "("
    need(text.count(start) == 1, "entry")
    offset = text.index(start)
    signature = text[offset : text.index("{", offset)]
    # The body for 16 rows consumes 32 floating-point accumulator vectors.
    # Emit 8, 16, 24 instead. All leftover complete groups use upstream code.
    first = text[offset : text.index("    for (; y < nr / 4; y++)", offset)]
    first = first.replace(start, "static void im_pack(")
    for old, new, count in (
        ("nr - nr % 16", "nr - nr % (R*4)", 1),
        ("y += 4)", "y += R)", 1),
        ("a_ptrs[4]", "a_ptrs[R]", 1),
        ("i < 3;", "i < R-1;", 1),
        ("acc_rows[16]", "acc_rows[4*R]", 1),
        ("acc_min_rows[16]", "acc_min_rows[4*R]", 1),
        ("i < 16;", "i < 4*R;", 3),
        ("rp < 4;", "rp < R;", 1),
    ):
        need(first.count(old) == count, "loop anchors")
        first = first.replace(old, new)
    first = (
        "template<int R>\n"
        + first
        + """
    if (nr>anr) im_stock(n,s+anr*bs,bs,vx,a_ptr_start+y*nb,nr-anr,nc);
#else
#error AVX512BW and AVX512DQ are required
#endif
#else
#error AVX512 required
#endif
}
"""
    )
    controls = """
static int im_mode=0;
static unsigned long long im_calls=0;
extern "C" void im_tile(int width) {
    __atomic_store_n(&im_mode,width,__ATOMIC_RELAXED);
    __atomic_store_n(&im_calls,0,__ATOMIC_RELAXED);
}
extern "C" unsigned long long im_hits(void) {
    return __atomic_load_n(&im_calls,__ATOMIC_RELAXED);
}
"""
    modes = "\n".join(
        f"case {w}: im_pack<{w // 4}>(n,s,bs,vx,vy,nr,nc); break;"
        for w in plan["treatments"]
    )
    dispatch = (
        signature
        + """{
    if(n==1024 && bs==3584 && nc==448 && (nr==52 || nr==24)){
        switch(__atomic_load_n(&im_mode,__ATOMIC_RELAXED)){
"""
        + modes
        + """
        default: im_stock(n,s,bs,vx,vy,nr,nc); return;
        }
        __atomic_fetch_add(&im_calls,1,__ATOMIC_RELAXED);
        return;
    }
    im_stock(n,s,bs,vx,vy,nr,nc);
}
"""
    )
    stock = text[offset:].replace(start, "static void im_stock(", 1)
    return (text[:offset] + stock + "\n" + first + controls + dispatch).encode()


def compile_panel(native, build_dir, folder, profile):
    raw = (native / "ggml/src/ggml-cpu" / UNIT).read_bytes()
    source = generate(raw, profile)
    return build._compile(native, build_dir, folder, UNIT, source)
