"""Verify the bundled build against each full offline unit, per device entry."""

from ironmule import ablation_evidence as trials
from ironmule._experience_store import encode, sha

from . import dream_pairs483_screen as g
from .dream_match import need

im = g.image


def symbol(a):
    name = g.symbol(a)
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def inventory(cube, ptx, refs):
    need(set(refs) == set(im.ARMS), "missing full builds")
    mapping = {symbol(a): a for a in g.ORDER}
    need(
        len(mapping) == len(g.ORDER) and ptx.count(b".entry ") == len(mapping),
        "wrong target count",
    )
    result = {}
    for key, flags, info, data in im.device._sections(cube):
        if not key.startswith(".text."):
            continue
        need(
            key in mapping
            and flags & 4
            and len(data) % 16 == 0
            and 0 < len(data) <= 65536
            and 1 <= info >> 24 <= 255,
            "wrong target",
        )
        a = mapping[key]
        need(a not in result, "duplicate kernel")
        definition = im.entry(ptx, key)
        sig = im.device.signature(cube, key[6:], [8] * 6 + [4] * 3)
        need(
            sig["code"] == sha(data)
            and sig["registers"] == info >> 24
            and sig["parameters"] == 9
            and sig["extent"] == 60,
            "different ABI",
        )
        if a in g.REFERENCES:
            old, raw = refs[a]
            need(
                old["unit"] == a
                and key == old["section"]
                and old["code"] == sig["code"]
                and data == raw
                and old["registers"] == sig["registers"]
                and old["parameters"] == 9
                and old["extent"] == 60,
                "failure to reproduce full target",
            )
        result[a] = (
            {
                "unit": a,
                "section": key,
                "bytes": len(data),
                "entry": sha(definition),
                **sig,
            },
            data,
            definition,
        )
    need(set(result) == set(g.ORDER), "missing device kernel")
    return result


def compare(programs, refs):
    need(
        set(programs) == set(g.ORDER) and set(refs) == set(im.ARMS),
        "incomplete bundled comparison",
    )

    def unit(name, desc):
        meta, body = desc[:2]
        need(sha(body) == meta["code"] and len(body) == meta["bytes"], "bytes changed")
        return trials.Program(
            name, body, encode([name, meta["parameters"], meta["extent"], 86])
        )

    def chain(a):
        writer = "tagged" if a[1:2] == "t" else "untagged"
        return trials.Pipeline(
            a, (unit("writer", refs[writer]), unit("reader", programs[a]))
        )

    return trials.inspect(
        chain(g.BASE),
        tuple((chain("c" + v + "p"), chain("c" + v + "g")) for v in "awt"),
        stage="reader",
    )


def parse(raw, meta):
    """Check symbol, address, byte order, opcode extent and end of body."""
    key = meta["unit"]
    size = meta["bytes"]
    need(
        type(raw) is bytes
        and 0 < len(raw) <= 1 << 20
        and key in g.NEW
        and symbol(key) == meta["section"]
        and type(size) is int
        and 0 < size <= 65536
        and size % 16 == 0,
        "wrong guarded stream",
    )
    lines = raw.splitlines(keepends=True)
    need(
        len(lines) == size // 8 + 1 and lines[0] == im.machine.HEAD.encode() + b"\n",
        "changed listing length",
    )
    body = bytearray(lines[0])
    for offset in range(0, size, 16):
        lo, hi = lines[1 + offset // 8 : 3 + offset // 8]
        need(
            64 <= len(lo) == len(hi) == len(lines[1]) <= 160
            and lo.startswith(f"        /*{offset:04x}*/ ".encode())
            and lo.endswith(b"*/\n")
            and hi[:-26] == b" " * (len(hi) - 26)
            and hi[-26:].startswith(b" /* 0x")
            and hi.endswith(b"*/\n"),
            "guarded listing format",
        )
        body.extend(lo[:17] + lo[17:].lstrip() + hi[-26:])
    # The historical parser has a 256 KiB cap. Use its fully checked
    # compact text whenever possible. Longer symbols use the same
    # per-instruction checks without any wildcard section match.
    if len(body) <= 256 << 10:
        return im.machine.parse(bytes(body), meta)
    return _extended(lines, meta)


def _extended(lines, meta):
    import struct

    raw = bytearray()
    code = []
    for lo, hi in zip(lines[1::2], lines[2::2], strict=True):
        low = im.machine.ROW.fullmatch(lo[:-1].decode("ascii"))
        high = im.machine.NEXT.fullmatch(hi[:-1].decode("ascii"))
        need(low and high and int(low[1], 16) == len(raw), "malformed opcode")
        raw += struct.pack("<QQ", int(low[3], 16), int(high[1], 16))
        words = low[2].strip().split()
        pred = words.pop(0) if words[0].startswith("@") else ""
        code.append(
            (pred, words.pop(0), " ".join(words).replace(".reuse", "").split(", "))
        )
    need(
        len(raw) == meta["bytes"] and sha(bytes(raw)) == meta["code"],
        "changed instruction",
    )
    return code
