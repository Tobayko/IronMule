"""Emit matched, offline-only SM86 diagnostics from the checked word algebra.

Treat the producer and consumer as one experiment. The ordinary expert
field remains usable by other kernels. There is deliberately no in-service
loader or device launch API exposed here.
"""

from ironmule._experience_store import encode, sha

from . import dream_pairs483_screen as g
from . import dream_pairs486_words as words
from .dream_match import need

base = g.prior
gen = g.CUDA
PLAN = "6b8b7164b0202a9152f596c6000ae963ef7a3e6519e31526b623f3a895f09b23"
HOST = "40e253fa5873652865b67039520653ee17331acf7f8cc5fd91d8a0df7807538f"
CHECK = "7a02e150b2f23c8d7e8ec36780252096eef5c20c742c54000d15d7ffd74f38d6"
UNITS = ("read0", "read1", "write")
CONTROLS = (g.BASE, "wg", "tg")
WRAPPER = """
void inspect487_@ID@(
        const int32_t *ids, int32_t *src, int32_t *dst,
        ggml_cuda_mm_id_tile_spec *table, int n, int used,
        int channels, uint3 width, int s1, int ss, bool inverse,
        int store, cudaStream_t stream) {
    @TARGET@<8><<<256,32,store*sizeof(mm_ids_helper_store),stream>>>
        (ids,src,dst,table,n,used,channels,width,s1,ss,inverse,store);
}
"""
# Active words are always checked. A complete legacy table still works.
# Empty entries and inter-entry integrity are checked in the separate
# full-table diagnostic, not inferred from a local checksum.
READ = """    const unsigned word=static_cast<unsigned>(tile.padding);
    int code480=0;
    int expert487;
    if (word==0u) {
        expert487=tile.expert;
    } else {
        if (!@VALID@) {
            __trap();
            return;
        }
        expert487=static_cast<int>(@EXPERT@);
        code480=static_cast<int>(@CODE@);
        if (code480!=0 && !(code480<=8 ?
                live==8 && ncols-tile.col_high>=code480 :
                tile.col_low>=8 && live==code480-8)) {
            __trap();
            return;
        }
    }
"""
TAG = """
static __device__ __forceinline__ int im487_pack(
        unsigned expert, int start, int count, int low) {
    const unsigned decision=static_cast<unsigned>(im480_tag(start,count,low));
    return static_cast<int>(@PACK@);
}
"""
FUNCTION = "static __device__ __forceinline__"


def catalog():
    """Factor by exact expression equality, without assuming ptxas equivalence."""
    formats = words.codecs.derive()
    readers, writers, pairs = [], [], {}
    _, spec = words.suite()
    for fmt, row in zip(formats, spec["programs"], strict=True):
        packed, *reader = words.operations(fmt)
        if packed not in writers:
            writers.append(packed)
        if reader not in readers:
            readers.append(reader)
        rid, wid = readers.index(reader), writers.index(packed)
        need(
            row["key"] == fmt.key
            and row["reader"] == rid
            and row["writer"] == wid
            and row["program"] == sha(encode([packed, *reader])),
            "wrong host program",
        )
        pairs[fmt.key] = (f"read{rid:02d}", f"write{wid:02d}")
    need(
        len(readers) == len(writers) == 28 and len(set(pairs.values())) == 56,
        "incomplete code space",
    )
    return (
        pairs,
        {f"read{i:02d}": r for i, r in enumerate(readers)},
        {f"write{i:02d}": v for i, v in enumerate(writers)},
    )


def name(arm):
    if arm in CONTROLS:
        return g.symbol(arm)
    need(
        type(arm) is str
        and arm
        in (
            "legacy",
            "tagged",
            *(f"{group}{i:02d}" for group in ("read", "write") for i in range(28)),
        ),
        "unknown code unit",
    )
    return "mm_ids_helper" if arm == "legacy" else "im_words487_" + arm


def _reader(original, arm, fields):
    """Transform only the tile's two accesses to the expert ID and tag."""
    old = gen._change(original, gen.READ_TAG.replace("IM480_FN", "IM275_FN"), "")
    old = gen._change(old, "tile.expert", "expert487", 2)
    valid, expert, code = fields
    probe = (
        READ.replace("@VALID@", valid)
        .replace("@EXPERT@", expert)
        .replace("@CODE@", code)
    )
    old = gen._change(old, gen.probe("tg"), probe)
    return gen._change(old, gen.name("tg"), name(arm), original.count(gen.name("tg")))


def _writer(stock, packed):
    original = gen.writer(stock, "tagged").decode("utf8")
    raw = gen.TAG.replace("IM480_FN", FUNCTION)
    logic = gen._change(gen._change(raw, "0x4800 + ", ""), "0x4808 + ", "8 + ")
    body = gen._change(original, raw, logic + TAG.replace("@PACK@", packed))
    return gen._change(
        body,
        "im480_tag(nex_prev,n_dumped,col_low)",
        "im487_pack(expert,nex_prev,n_dumped,col_low)",
        2,
    )


def complete(header, producer, key):
    """Return both *full* sources. No foreign pairings or kernel bodies."""
    pairs, readers, writers = catalog()
    need(type(key) is str and key in pairs, "unregistered code pair")
    a, b = pairs[key]
    original = gen.lower(header, "tg")
    need(sha(original) == g.address.PINS["tg"], "changed reader")
    body = _reader(original.decode("utf8"), a, readers[a])
    helper = _writer(producer, writers[b])
    return body.encode("utf8"), helper.encode("utf8")


def _consumer(stock, header, rows):
    kernels = {}
    for a in CONTROLS:
        src = header if a == g.BASE else gen.lower(header, a)
        kernels[a] = g.wrap(g.chunk(src, a), a)
    original = g.chunk(gen.lower(header, "tg"), "tg")
    for a, fields in rows.items():
        core = _reader(original, a, fields)
        temp = gen._change(core, name(a), g.symbol("tg"))
        wrapped = gen._change(g.wrap(temp, "tg"), g.symbol("tg"), name(a), 2)
        wrapped = gen._change(wrapped, "inspect483_tg", "inspect487_" + a)
        need("_stg" not in core and "_s" + a not in wrapped, "unexpected helper suffix")
        kernels[a] = wrapped.replace("_stg", "_s" + a)
    text = stock[base.INSTANTIATION]
    need(sha(text) == g.UNIT, "wrong reader unit")
    body = gen._change(
        text.decode("utf8"),
        "DECL_MMQ_CASE(GGML_TYPE_Q4_K);",
        "\n".join(kernels.values()),
    )
    need(body.count("<<<") == 17 and body.count("__trap();") == 28, "reader extent")
    return body, kernels


def _producer(stock, rows):
    need(sha(stock) == gen.PRODUCER, "wrong producer unit")
    original = stock.decode("utf8")
    first = "template <int n_expert_used_template>\n__launch_bounds__"
    stop = "\ntemplate <int n_expert_used_template>\nstatic void launch_mm_ids_helper"
    kernels = {"legacy": gen._between(original, first, stop)}
    for a in ("tagged", *rows):
        body = (
            gen.writer(stock, "tagged").decode("utf8")
            if a == "tagged"
            else _writer(stock, rows[a])
        )
        start = "#ifndef " + gen.MARKER
        source = gen._between(body, start, stop)
        need(
            body.replace(source, kernels["legacy"]) == original,
            "changed helper boundary",
        )
        unique = gen._change(source, "void mm_ids_helper(", "void " + name(a) + "(")
        unique = unique.replace("im480_tag", "im480_tag_" + a).replace(
            "im487_pack", "im487_pack_" + a
        )
        kernels[a] = unique + WRAPPER.replace("@ID@", a).replace("@TARGET@", name(a))
    return original + "\n" + "\n".join(list(kernels.values())[1:]), kernels


def study(stock, raw, plan, checked, host):
    """Lock controls, host expressions, compiler and complete unit manifest."""
    need(
        sha(raw["plan487.md"]) == PLAN
        and sha(encode(host)) == HOST
        and sha(encode(checked)) == CHECK
        and checked["plan"] == HOST
        and checked["result"] == host["expected"],
        "missing arithmetic evidence",
    )
    official, steps = base.propose(stock, raw)
    need(encode(plan) == encode(official), "changed reference")
    header = base.parent(stock, raw)
    pairs, readers, writers = catalog()
    chunks = list(readers.items())
    units, sources = {}, {}
    for i, unit in enumerate(UNITS):
        producer = unit == "write"
        if producer:
            k = base.WRITER
            body, kernels = _producer(stock[k], writers)
        else:
            k = base.INSTANTIATION
            body, kernels = _consumer(stock, header, dict(chunks[i * 14 : i * 14 + 14]))
        for a in kernels:
            if a != "legacy":
                need(body.count(name(a)) == 2, "wrong target count")
        files = stock | {k: body.encode("utf8")}
        recipe = steps["writer" if producer else "reader"]
        units[unit] = {
            "files": sha(encode({p: sha(data) for p, data in files.items()})),
            "source": sha(files[k]),
            "recipe": sha(encode(recipe)),
            "arms": list(kernels),
            "entries": {
                a: {"name": name(a), "hash": sha(b.encode("utf8"))}
                for a, b in kernels.items()
            },
        }
        sources[unit] = files, recipe
    return sources, {
        "pairs": {k: list(v) for k, v in pairs.items()},
        "units": units,
        "toolchain": plan["toolchain"],
        "plan": PLAN,
        "host": HOST,
        "reference": sha(encode(plan)),
        "verified": CHECK,
        "service": False,
        "execute": False,
    }
