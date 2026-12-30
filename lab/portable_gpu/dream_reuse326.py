"""Instrument packet-local weight reuse independently of the arithmetic.

A and AA read one copy. The intervention alternates identical, disjoint
copies within each expert. The placebo switches the whole copy. All three
call a single function with the same instruction stream for packet choice.
"""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_packed308 as gen
from .dream_match import need

BASE = "92f4781b8363e4b7ba5755c30737462a87bdfa308c15b0b7b88030ecbd36c84b"
REFERENCE = "271bfb95ea802922ad67cd1cf8a9a90e3653db08b4960f8d32a96619b9939596"
LESSON = "16e38aa7032c0a9899d24b0aa7434feb914d3fd5a7a26410b1bd579c2699b6f9"
ROUNDS = range(1, 9)
BYTES = 256 * 8 * 144


def choose(advice, book, flags, cache):
    """Stop when the earlier trial or the current working set is inapplicable."""
    need(
        sha(encode(advice)) == LESSON
        and sha(encode(book) + b"\n") == gen.BOOK
        and not advice["training_labels"]
        and advice["next"] == "pause"
        and advice["required"].endswith("offline_bandwidth_ablation"),
        "unknown precursor",
    )
    need(type(cache) is int and cache > 0, "missing cache size")
    extra = [
        sum(count for n, count in row["frequency"] if len(gen.baseline.groups(n, 3)) > 1)
        for row in book["inputs"]
    ]
    footprint = [r["experts"] * BYTES for r in book["inputs"]]
    if not gen.baseline.cpu.ISA.issubset(flags) or not any(
        x and size > cache for x, size in zip(extra[:48], footprint[:48], strict=True)
    ):
        return {"action": "pause", "adopt": False}
    return {
        "action": "ablate_address_reuse",
        "source": BASE,
        "hardware_cache_bytes": cache,
        "payload_bytes_per_expert": BYTES,
        "observed_active_bytes": footprint,
        "extra_experts": extra,
        "source_panels": gen.BOOK,
        "traffic_measured": False,
        "adopt": False,
        "g2": False,
    }


def _change(text, before, after):
    need(text.count(before) == 1, "changed worker")
    return text.replace(before, after)


def generate(packet):
    original = gen.generate(packet)
    need(sha(original) == BASE, "different arithmetic")
    text = original.decode()
    prefix = text[:text.index("template<int arm>")]
    prefix = _change(prefix, "static Bank banks[groups];", "static Bank banks[groups], replica[groups];")
    check = "send(digest(bank.data(),bank.size()*sizeof(block_q4_Kx8)));"
    prefix = _change(prefix, check, check + """
        auto &copy=replica[b];
        copy=bank;
        const size_t size=copy.size()*sizeof(block_q4_Kx8);
        check(copy.data()!=bank.data() && !std::memcmp(copy.data(),bank.data(),size));
        send(digest(copy.data(),size));""")
    # Keep the entire prior reduction, changing only the packet's base address.
    fn = text[text.index("    if constexpr(arm&2)"):text.index("using Path=")]
    fn = """[[gnu::noipa]] static Counts execute(Panel& data,int alternate,int initial) {
    constexpr int arm=7;
""" + fn
    fn = _change(fn, """    int calls=0;
    const auto *base=banks[data.projection].data();""", """    Counts count;
    const auto p=data.projection;
    const block_q4_Kx8 *const copies[2]={banks[p].data(),replica[p].data()};""")
    fn = _change(fn, "const auto *x=base+e*channels;", "int packet=0;")
    fn = _change(fn, "float *dst[3];", """const int slot=initial^(packet&alternate);
            const auto *x=copies[slot]+e*channels;
            count.used[slot]++;
            count.width[take]++;
            count.changes+=(packet!=0)*alternate;
            count.unique+=(packet==0 || (packet==1 && alternate));
            packet++;
            float *dst[3];""")
    fn = _change(fn, "++calls;", "")
    fn = _change(fn, "return calls;", "return count;")
    main = text[text.index("int main("):text.index("    for(int pos=0;pos<32;pos++){")]
    main = _change(_change(main, "trial<=7", "trial<=8"), "IM308v1", "IM326v1")
    out = Path(__file__).with_suffix(".cpp").read_text()
    for key, block in (("PRELUDE", prefix), ("FUNCTION", fn), ("MAIN", main)):
        out = _change(out, "@" + key + "@", block)
    need("@" not in out and "system(" not in out and out.count("execute(") == 2, "wrong lowering")
    return out.encode()
