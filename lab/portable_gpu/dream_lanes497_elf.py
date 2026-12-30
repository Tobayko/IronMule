"""Bind SM86 stack, launch arguments and disassembly to the exact selected body."""

import struct

from ironmule._experience_store import encode, sha

from . import dream_lanes495_cuda as design
from . import dream_pairs483_image as short
from .dream_match import need

im = short.im
HEADER = struct.Struct("<IIQQQQIIQQ")
SYMBOL = struct.Struct("<IBBHQQ")
INFO = struct.Struct("<BBHII")


def _name(table, i):
    end = table.find(b"\0", i)
    need(0 < i < end and end - i <= 4096, "invalid name")
    return table[i:end].decode("ascii")


def attributes(image):
    """For each symbol, cross-check the global table and the .text header."""
    sections = list(im.device._sections(image))
    root = struct.unpack_from("<Q", image, 40)[0]
    count, index = struct.unpack_from("<HH", image, 60)
    rows = [HEADER.unpack_from(image, root + HEADER.size * j) for j in range(count)]

    def read(row):
        off, n = row[4:6]
        need(off + n <= len(image), "extent")
        return image[off : off + n]

    tables = [row for row in rows if row[1] == 2]
    need(
        len(tables) == 1 and tables[0][9] == SYMBOL.size and rows[index][1] == 3,
        "no symtab",
    )
    names = read(rows[index])
    table = tables[0]
    j = table[6]
    need(
        j < count and rows[j][1] == 3 and table[5] % SYMBOL.size == 0,
        "missing symbol names",
    )
    strings = read(rows[j])
    syms = list(SYMBOL.iter_unpack(read(table)))
    lookup = {}
    sections_seen = set()
    for entry, (at, kind, _, idx, start, n) in enumerate(syms):
        if kind & 15 != 2 or idx == 0:
            continue
        need(
            idx < count
            and rows[idx][1] == 1
            and rows[idx][2] & 4
            and start == 0
            and rows[idx][5] == n,
            "wrong text binding",
        )
        tag = ".text." + _name(strings, at)
        need(
            tag == _name(names, rows[idx][0]) and tag not in sections_seen,
            "misbound symbol",
        )
        sections_seen.add(tag)
        lookup[entry] = tag
    targets = {k: x >> 24 for k, _, x, _ in sections if k.startswith(".text.")}
    note = [s for k, _, _, s in sections if k == ".nv.info"]
    need(
        len(note) == 1
        and set(targets) == sections_seen
        and len(note[0]) % INFO.size == 0
        and len(targets) == len(lookup),
        "incomplete symbol mapping",
    )
    parsed = {t: {} for t in targets}
    for fmt, k, n, symbol, value in INFO.iter_unpack(note[0]):
        need(
            fmt == 4 and n == 8 and k in (0x2F, 0x11, 0x12) and symbol in lookup,
            "unknown entry attribute",
        )
        key = lookup[symbol]
        label = {0x2F: "registers", 0x11: "frame", 0x12: "stack"}[k]
        need(label not in parsed[key], "repeated attribute")
        parsed[key][label] = value
    for k, data in parsed.items():
        need(
            set(data) == {"registers", "frame", "stack"}
            and data["registers"] == targets[k],
            "inconsistent register limit",
        )
    return parsed


def section(program):
    name = design.symbol(program)
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def inventory(cube, ptx, programs):
    need(
        type(cube) is type(ptx) is bytes
        and type(programs) is tuple
        and 0 < len(programs) <= 8,
        "empty bundle",
    )
    metadata = attributes(cube)
    names = {section(p): p for p in programs}
    need(
        len(names) == len(programs) == ptx.count(b".entry ")
        and set(names) == set(metadata),
        "wrong panel",
    )
    bodies = {
        k: s for k, _, _, s in im.device._sections(cube) if k.startswith(".text.")
    }
    result = {}
    for key, p in names.items():
        args = im.device.signature(cube, key[6:], [8] * 6 + [4] * 3)
        info = metadata[key]
        body = bodies[key]
        declaration = im.entry(ptx, key)
        need(
            len(body) % 16 == 0
            and 0 < len(body) <= 65536
            and args["registers"] == info["registers"]
            and 0 < args["registers"] < 256
            and args["extent"] == 60
            and args["parameters"] == 9
            and args["code"] == sha(body),
            "changed entry",
        )
        meta = {
            **args,
            **info,
            "section": key,
            "unit": p.key,
            "bytes": len(body),
            "entry": sha(declaration),
        }
        if p.key in design.CONTROLS:
            need(
                args["code"]
                == (design.PAIRED_CODE if p.paired else design.PARENT_CODE),
                "control failed to reproduce",
            )
        result[p.key] = (meta, body, declaration)
    return result


def instructions(program, stream, meta, worker, pin):
    key = section(program)
    need(
        type(meta) is dict
        and type(stream) is bytes
        and 0 < len(stream) <= 1 << 20
        and meta["section"] == key
        and meta["unit"] == program.key
        and type(worker) is dict
        and sha(encode(worker)) == pin
        and worker["stdout"] == sha(stream)
        and worker["stderr"] == sha(b"")
        and type(worker["status"]) is int
        and worker["status"] == 0
        and worker["children"] == []
        and worker["tag"] == "sass497" + program.key,
        "unbound listing",
    )
    lines = stream.splitlines(keepends=True)
    n = meta["bytes"]
    need(
        type(n) is int
        and n % 16 == 0
        and 0 < n <= 65536
        and len(lines) == n // 8 + 1
        and lines[0] == im.machine.HEAD.encode() + b"\n",
        "truncated code",
    )
    need(
        all(
            64 <= len(s) == len(lines[1]) <= 160 and s.endswith(b"*/\n")
            for s in lines[1:]
        ),
        "noncanonical asm",
    )
    return short._extended(lines, meta)
