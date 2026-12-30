"""CPU-only sandbox protocol for the lossless Q4_K pack and unpack study."""

import struct
from itertools import product

import numpy as np

from ironmule import expert_stripe_program as program
from ironmule._experience_store import encode, sha

from . import dream_stripes655_regions as regions
from .dream_match import need

layout = program.layout
MASKED = "91fcc850a9a2da3cd8044ad297b10c8350ae848686991dce443afc62b8078c79"
SHADOW = regions.SHADOW
MAGIC = b"IMQ4K001"
FORMAT = struct.Struct("<8sIIIIII64s32x")
REJECT = b"invalid private layout\n"
LIMIT = 12
SIZE = layout.PLANE * LIMIT
PREFIX = r"""#include <cstdio>
#include <cstring>
#include <climits>
static_assert(CHAR_BIT==8 && sizeof(unsigned)==4);
static constexpr unsigned plane=589824u, capacity=12u;
alignas(128) static unsigned char src[capacity*plane], dst[capacity*plane];
static int reject() { return std::fputs("invalid private layout\n",stdout)<0 ? 2 : 0; }
static unsigned word(const unsigned char *p) {
    return p[0]|unsigned(p[1])<<8|unsigned(p[2])<<16|unsigned(p[3])<<24;
}
"""
OPEN = r"""
int main() {
    unsigned char header[128]={};
    auto *f=std::fopen("/vectors","rb");
    if (!f) return 1;
    if (std::fread(header,1,128,f)!=128 || std::memcmp(header,"IMQ4K001",8)) return reject();
    const unsigned reverse=word(header+8), count=word(header+12);
    if (reverse>1 || !count || count>capacity || word(header+16)!=512 || word(header+20)!=8
        || word(header+24)!=9 || word(header+28)!=16) return reject();
    for(unsigned i=96;i<128;++i) if(header[i]) return reject();
    using transform=void(*)(const unsigned char *,unsigned char *);
    transform run=nullptr;
"""
CLOSE = r"""
    if(!run) return reject();
    const unsigned bytes=count*plane;
    if(std::fread(src,1,bytes,f)!=bytes || std::fgetc(f)!=EOF || std::ferror(f)) return reject();
    if(std::fclose(f)) return 3;
    for(unsigned i=0;i<bytes;i+=plane) run(src+i,dst+i);
    return std::fwrite(dst,1,bytes,stdout)==bytes && !std::fflush(stdout) ? 0 : 4;
}
"""


def arms(summary):
    need(sha(encode(summary)) == MASKED, "unverified first panel")
    return program.panel(tuple(layout.Stripe(**s) for s in summary["model"]["options"]))


def emit(options):
    need(
        type(options) is tuple and len(set(options)) == len(options) == 8,
        "incomplete factorial",
    )
    content = [PREFIX]
    for shape in options:
        for reverse in (False, True):
            content.append(program.render(shape, reverse))
    content.append(OPEN)
    for shape in options:
        tag = shape.identity()
        forward, back = (program.label(shape, v) for v in (False, True))
        content.append(
            f'    if(!std::memcmp(header+32,"{tag}",64)) run=reverse ? {back} : {forward};'
        )
    content.append(CLOSE)
    cooked = "\n".join(content).encode("ascii")
    need(
        len(cooked) < 32768 and cooked.count(b"__builtin_memcpy(") == 32,
        "foreign target",
    )
    return cooked


def wrap(shape, reverse, data):
    need(
        type(shape) is layout.Stripe
        and type(reverse) is bool
        and type(data) is bytes
        and 0 < len(data) <= SIZE
        and len(data) % layout.PLANE == 0,
        "invalid operand size",
    )
    return (
        FORMAT.pack(
            MAGIC,
            int(reverse),
            len(data) // layout.PLANE,
            512,
            8,
            9,
            16,
            shape.identity().encode("ascii"),
        )
        + data
    )


def independent(shape, source):
    """Gather untouched packets in physical order, independently of generated offsets."""
    need(
        type(source) is bytes
        and 0 < len(source) <= SIZE
        and len(source) % layout.PLANE == 0,
        "invalid plane count",
    )
    stream = regions.stream(shape)
    data = np.frombuffer(source, dtype="V16").reshape(-1, 36864)
    packed = data[:, stream].copy(order="C")
    need(
        packed.shape == data.shape and packed.nbytes == len(source), "incomplete gather"
    )
    return packed.tobytes()


def synthetic():
    # A unique first word in each packet, plus nontrivial high and low bytes.
    a = np.arange(SIZE // 16, dtype="<u4")
    return (
        np.column_stack((a, ~a, a * 0x10204081, (a << 24) | (a >> 8)))
        .astype("<u4")
        .tobytes()
    )


def fault_inputs(shape):
    src = wrap(shape, False, synthetic()[: layout.PLANE])

    def alternate(offset):
        return src[:offset] + bytes([src[offset] ^ 2]) + src[offset + 1 :]

    return {
        "version": alternate(7),
        "order": alternate(8),
        "identity": alternate(32),
        "short": src[:-1],
        "extra": src + b"0",
        "width": alternate(28),
    }


def commands(options):
    need(type(options) is tuple and len(options) == 8, "bad panel")
    for k, item in enumerate(options):
        # Both directions receive an independently prepared input.
        for group, reverse in product(("positions", "observed"), (False, True)):
            yield f"stripe656{k}{group}{int(reverse)}", item, group, reverse
    for name in fault_inputs(options[0]):
        yield "invalid656" + name, options[0], name, False


def batches(options, observed):
    need(type(observed) is bytes and len(observed) == SIZE, "missing reference weights")
    originals = {"positions": synthetic(), "observed": observed}
    probes = fault_inputs(options[0])
    for name, shape, group, reverse in commands(options):
        if group in probes:
            yield name, probes[group], REJECT
        else:
            source = originals[group]
            after = independent(shape, source)
            left, right = (after, source) if reverse else (source, after)
            yield name, wrap(shape, reverse, left), right


def declaration(options, observed):
    schedule = {}
    for k, x, y in batches(options, observed):
        need(
            k.isalnum()
            and k not in schedule
            and 0 < len(x) < 8 << 20
            and 0 < len(y) < 8 << 20,
            "bad operand",
        )
        schedule[k] = {
            "inputs": sha(x),
            "size": len(x),
            "output": sha(y),
            "bytes": len(y),
        }
    need(
        len(schedule) == 38
        and len({d["inputs"] for d in schedule.values()}) == 38
        and sum(v["bytes"] for v in schedule.values()) == 226492416 + 6 * len(REJECT),
        "wrong coverage",
    )
    return dict(
        order=list(schedule),
        schedule=schedule,
        program=sha(emit(options)),
        templates=[
            {"shape": s.wire(), "layout": s.identity(), "proof": program.program(s)[-1]}
            for s in options
        ],
        samples={"positions": sha(synthetic()), "observed": sha(observed)},
        **SHADOW,
    )
