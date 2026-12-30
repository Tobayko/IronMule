"""Independent triage of V602's rejected SM86 units.

An outlined device function violates the flat entry contract. This
inspector can only preserve rejection and explain the code and resource
costs. Its output is never a replacement for the ordinary acceptance path.
"""

import struct

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import sha

from . import dream_sparse602_image as census
from .dream_match import need

elf = census.original.elf
im = census.im


def _attributes(image):
    need(
        type(image) is bytes and 64 <= len(image) <= 4 << 20, "unbounded rejected image"
    )
    sections = list(im.device._sections(image))
    root = struct.unpack_from("<Q", image, 40)[0]
    count, index = struct.unpack_from("<HH", image, 60)
    need(
        0 < index < count <= 512 and root + count * elf.HEADER.size <= len(image),
        "bad section table",
    )
    rows = [
        elf.HEADER.unpack_from(image, root + elf.HEADER.size * i) for i in range(count)
    ]

    def read(row):
        off, n = row[4:6]
        need(off + n <= len(image), "invalid section extent")
        return image[off : off + n]

    tables = [row for row in rows if row[1] == 2]
    need(
        len(tables) == 1 and tables[0][9] == elf.SYMBOL.size and rows[index][1] == 3,
        "no symbol table",
    )
    names = read(rows[index])
    table = tables[0]
    j = table[6]
    need(
        j < count and rows[j][1] == 3 and table[5] % elf.SYMBOL.size == 0,
        "missing symbol names",
    )
    strings = read(rows[j])
    syms = list(elf.SYMBOL.iter_unpack(read(table)))
    targets = {k: x >> 24 for k, _, x, _ in sections if k.startswith(".text.")}
    note = [s for k, _, _, s in sections if k == ".nv.info"]
    need(
        len(note) == 1 and len(note[0]) == 32 * elf.INFO.size and len(targets) == 8,
        "wrong entry or note count",
    )
    parents = {}
    children = {}
    lookup = {}
    for entry, (at, kind, vis, idx, start, n) in enumerate(syms):
        if kind & 15 != 2 or idx == 0:
            continue
        need(
            idx < count
            and rows[idx][1] == 1
            and rows[idx][2] & 4
            and start % 16 == n % 16 == 0
            and 0 < n
            and start + n == rows[idx][5],
            "misbound symbol",
        )
        sec = elf._name(names, rows[idx][0])
        label = elf._name(strings, at)
        need(sec in targets, "unrelated entry")
        if (kind, vis) == (2, 16):
            need(
                start == 0 and sec == ".text." + label and sec not in parents,
                "parent binding",
            )
            parents[sec] = entry
        else:
            need(
                (kind, vis) == (34, 0)
                and 0 < start
                and 0 < n <= 512
                and label == f"$__internal_{len(children)}_$__cuda_sm70_shflsync_idx_p"
                and sec not in children,
                "unknown child",
            )
            children[sec] = (entry, label, start, n)
        lookup[entry] = {}
    need(
        set(targets) == set(parents) == set(children) and len(lookup) == 16,
        "incomplete rejection",
    )
    for fmt, k, n, symbol, value in elf.INFO.iter_unpack(note[0]):
        need(
            fmt == 4
            and n == 8
            and k in (47, 17, 18)
            and symbol in lookup
            and k not in lookup[symbol],
            "bad resource tag",
        )
        lookup[symbol][k] = value
    result = {}
    for sec, i in parents.items():
        p = lookup[i]
        h, label, offset, size = children[sec]
        need(
            set(p) == {47, 17, 18}
            and 118 < p[47] == targets[sec] <= 255
            and lookup[h] == {17: 0}
            and p[17] == p[18] == 0,
            "unsupported rejection reason",
        )
        result[sec] = {
            "frame": p[17],
            "stack": p[18],
            "registers": p[47],
            "outlined": [label, offset, size],
            "refusals": ["outlined", "registers"],
            "eligible": False,
            "service": False,
            "grant": False,
        }
    return result


def rejected(cube, ptx):
    need(
        type(ptx) is bytes and 0 < len(ptx) <= 16 << 20 and ptx.count(b".entry ") == 8,
        "wrong rejected declarations",
    )
    try:
        census.inventory(cube, ptx)
    except ValueError as exc:
        need(
            str(exc) == "unverified CPU experiment (wrong text binding)",
            "different rejection",
        )
    else:
        raise ValueError("not a rejected image")
    targets = _attributes(cube)
    names = {census.section(p): p for p in warp.programs()}
    need(set(targets) == set(names), "unknown symbol")
    result = {}
    for k, flags, index, words in im.device._sections(cube):
        if not k.startswith(".text."):
            continue
        need(
            k in targets
            and flags & 4
            and 0 < len(words) <= 65536
            and len(words) % 16 == 0,
            "wrong rejected extent",
        )
        a = names[k]
        meta = targets[k]
        sig = im.device.signature(cube, k[6:], [8] * 6 + [4] * 3)
        declaration = im.entry(ptx, k)
        need(
            a.key not in result
            and sig["name"] == k[6:]
            and sig["code"] == sha(words)
            and sig["registers"] == meta["registers"] == index >> 24
            and sig["extent"] == 60
            and sig["parameters"] == 9
            and declaration.count(b"dp4a.s32.s32 ") == 64 * a.planes,
            "wrong rejected binding",
        )
        record = {
            **sig,
            **meta,
            "section": k,
            "unit": a.key,
            "entry": sha(declaration),
            "bytes": len(words),
        }
        result[a.key] = (record, words, declaration)
    need(
        len(result) == 8 and len({m["code"] for m, _, _ in result.values()}) == 8,
        "unresolved rejected alias",
    )
    return result
