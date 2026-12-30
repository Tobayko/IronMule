"""Frozen SM86 load experiment. Standard library only, no driver access.

The operator authenticates the files before starting an isolated worker.
This module checks the binary ABI again, including parameter ordinals in
.nv.info. It cannot start a server or approve spending.
"""

import hashlib
import json
import struct

POLICY = "7427a35da9d23b0b5f6fe757d30bf8c717f087b6cf5aae56649018baaaa82271"
V280 = "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e"
ARMS = ("routed", "expanded", "packed", "separate", "permuted", "reuse")
SMEM = dict(zip(ARMS, (40992, 41248, 24864, 24864, 22816, 22816)))
REGS = dict(zip(ARMS, (140, 130, 96, 104, 104, 101)))
LENGTHS = (52,) * 4 + (110,) * 4 + (2, 7, 17, 43, 65, 101, 171, 256)
ROUNDS, INNER = 11, 8
ORDERS = ("ABA", "BAA")
BANK = 256 * 512 * 8 * 144
SLAB = 16 << 20
OFFSETS = {"gate": 1180930176, "up": 1335144576}
ROWS = 512
SIZE = 22016023168
EPILOGUE = b""".version 8.0
.target sm_86
.address_size 64
.visible .entry oracle_glu(.param .u64 input_pair, .param .u64 output_f)
.reqntid 256,1,1
{
    .reg .b32 %r<4>;
    .reg .b64 %d<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %d0, [input_pair];
    ld.param.u64 %d1, [output_f];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mad.lo.u32 %r2, %r0, 256, %r1;
    mul.wide.u32 %d2, %r2, 8;
    mul.wide.u32 %d3, %r2, 4;
    add.u64 %d4, %d0, %d2;
    add.u64 %d5, %d1, %d3;
    ld.global.v2.f32 {%f0,%f1}, [%d4];
    mul.ftz.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f3, %f2;
    add.ftz.f32 %f4, %f3, 0f3F800000;
    div.approx.ftz.f32 %f5, %f0, %f4;
    mul.ftz.f32 %f6, %f1, %f5;
    st.global.f32 [%d5], %f6;
    ret;
}
"""


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def encode(x):
    return json.dumps(
        x, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def salt(tag):
    return bytes.fromhex(POLICY) + bytes.fromhex(V280) + encode(tag)


def rank(values, key):
    return sorted(values, key=lambda x: digest(salt([key, x])))


def blocks(panel):
    need(type(panel) is int and 0 <= panel < len(LENGTHS), "bad shape")
    for r in range(ROUNDS):
        tests = [(arm, order) for arm in ARMS[1:] for order in ORDERS]
        for arm, order in rank(tests, [panel, r]):
            yield r, arm, order


def fast(d):
    need(type(d) is int and 1 <= d <= 512, "divisor")
    power = (d - 1).bit_length()
    return ((1 << 32) * ((1 << power) - d) // d + 1, power, d)


def args(arm, n, addresses):
    """Match the pinned ggml launch. Width, value tuples, no C pointer coercion."""
    need(
        arm in ARMS
        and type(n) is int
        and 2 <= n <= 256
        and type(addresses) is tuple
        and len(addresses) == len(set(addresses)) == 6
        and all(type(i) is int and 0 < i < 1 << 64 and i % 16 == 0 for i in addresses),
        "invalid launch",
    )
    cols = n * 8
    word = [(8, p) for p in addresses]
    if arm != ARMS[0]:
        return word + [(4, cols), (4, 2), (4, 0)]
    return word + [
        (8, 0),
        (8, 0),
        (4, 2),
        (4, 0),
        (8, 0),
        (8, 0),
        (12, fast(8)),
        (4, 512),
        (4, cols),
        (4, 8),
        (4, cols),
        (4, 512),
        (12, fast(1)),
        (12, fast(1)),
        (4, 4096),
        (4, 576),
        (4, 4096),
        (12, fast(1)),
        (12, fast(1)),
        (4, 1048576),
        (4, n * 576),
        (4, cols * 512),
        (12, fast(n + 256)),
    ]


def _sections(image):
    need(image[:7] == b"\x7fELF\x02\x01\x01" and len(image) >= 64, "not cubin")
    arch = struct.unpack_from("<H", image, 18)[0]
    base = struct.unpack_from("<Q", image, 40)[0]
    stride, count, strings = struct.unpack_from("<HHH", image, 58)
    need(
        arch == 190
        and image[48] == 86
        and stride == 64
        and 0 < strings < count
        and base + stride * count <= len(image),
        "not SM86",
    )

    def header(i):
        return struct.unpack_from("<IIQQQQIIQQ", image, base + i * stride)

    start, n = header(strings)[4:6]
    names = image[start : start + n]
    for i in range(count):
        off, kind, flags, _, start, size, _, info, _, _ = header(i)
        name = names[off : names.index(b"\0", off)].decode("ascii")
        if kind in (1, 0x70000000):
            need(start + size <= len(image), "incomplete section")
            yield name, flags, info, image[start : start + size]


def signature(image, name, widths):
    offsets = []
    pos = 0
    for width in widths:
        align = 8 if width == 8 else 4
        pos = (pos + align - 1) & -align
        offsets.append(pos)
        pos += width
    matches = [
        item
        for item in _sections(image)
        if item[0] in (".text." + name, ".nv.info." + name)
    ]
    need(len(matches) == 2, "missing or repeated symbol")
    (desc, _, _, raw), (text, flags, info, code) = sorted(matches)
    need(
        desc == ".nv.info." + name
        and text == ".text." + name
        and flags & 4
        and len(code) > 0
        and len(code) % 16 == 0,
        "wrong symbol type",
    )
    i = 0
    params = []
    extents = []
    while i < len(raw):
        fmt, key, size = struct.unpack_from("<BBH", raw, i)
        i += 4
        if fmt == 4:
            need(i + size <= len(raw), "short metadata")
            if key == 0x17:
                need(size == 12, "invalid argument descriptor")
                zero, slot, at, flag = struct.unpack_from("<IHHI", raw, i)
                need(zero == 0 and flag & 0xFFFFF == 0x1F000, "unknown argument")
                params.append((slot, at, (flag >> 20) * 4))
            elif key == 0x0A:
                need(size == 8, "wrong parameter block")
                extents.append(struct.unpack_from("<HH", raw, i + 4))
            i += size
        elif fmt == 3 and key == 0x19:
            extents.append((352, size))
        else:
            need(fmt in (1, 2, 3), "unreadable attribute")
    need(
        i == len(raw)
        and extents == [(352, pos)] * 2
        and params[::-1]
        == [(j, x, y) for j, (x, y) in enumerate(zip(offsets, widths))],
        "launch does not match cubin",
    )
    return {
        "name": name,
        "code": digest(code),
        "registers": info >> 24,
        "parameters": len(widths),
        "extent": pos,
        "info": digest(raw),
        "image": digest(image),
    }


def verify(raw, get):
    need(digest(raw) == V280, "different device audit")
    table = json.loads(raw)["images"]
    need(set(table) == set(ARMS), "wrong arm set")
    result = {}
    for arm in ARMS:
        item = table[arm]
        data = get(arm)
        need(digest(data) == item["image"], "wrong cubin")
        widths = [w for w, _ in args(arm, 2, (16, 32, 48, 64, 80, 96))]
        meta = signature(data, item["section"][6:], widths)
        need(
            meta["code"] == item["code"]
            and meta["registers"] == item["registers"] == REGS[arm],
            "altered code",
        )
        result[arm] = dict(**meta, dynamic=SMEM[arm])
    return result
