"""Preserve flat-reader vetoes and report precisely bounded helpers.

Inspection is purely diagnostic. No section in a non-flat unit can
qualify, including an entry that has no helper of its own.
"""

import re
import struct

from ironmule._experience_store import encode, sha

from . import dream_sparse602_image as census
from . import dream_sparse605_structure as structural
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
        len(note) == 1
        and 24 * elf.INFO.size <= len(note[0]) <= 40 * elf.INFO.size
        and len(note[0]) % elf.INFO.size == 0
        and len(targets) == 8,
        "wrong entry or note count",
    )
    parents = {}
    children = {}
    order = 0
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
            and start + n <= rows[idx][5],
            "misbound symbol",
        )
        sec = elf._name(names, rows[idx][0])
        label = elf._name(strings, at)
        need(sec in targets, "unrelated entry")
        if (kind, vis) == (2, 16):
            need(
                start == 0
                and n == rows[idx][5]
                and sec == ".text." + label
                and sec not in parents,
                "parent binding",
            )
            parents[sec] = entry
        else:
            prefix = f"$__internal_{order}_$__cuda_sm70_"
            need(
                (kind, vis) == (34, 0)
                and start > 0
                and n <= 512
                and label.startswith(prefix)
                and label[len(prefix) :]
                in ("shflsync_idx", "shflsync_idx_p", "warpsync"),
                "unrecognized helper",
            )
            group = children.setdefault(sec, [])
            need(
                len(group) < 2
                and (not group or start == group[-1][2] + group[-1][3])
                and sec in parents
                and label[len(prefix) :] not in {a[1] for a in group},
                "overlapping helper",
            )
            group.append([entry, label[len(prefix) :], start, n])
            order += 1
        lookup[entry] = {}
    need(
        set(targets) == set(parents)
        and len(lookup) == 8 + order
        and len(note[0]) == (24 + order) * elf.INFO.size,
        "unrecognized note count",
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
        group = children.get(sec, [])
        need(
            set(p) == {47, 17, 18}
            and 0 < p[47] == targets[sec] <= 255
            and all(lookup[y[0]] == {17: 0} for y in group)
            and (not group or group[-1][2] + group[-1][3] == syms[i][5]),
            "bad member attributes",
        )
        result[sec] = {
            "frame": p[17],
            "stack": p[18],
            "registers": p[47],
            "children": [item[1:] for item in group],
            "flat_unit": not order,
        }
    if not order:
        normal = elf.attributes(image)
        need(
            normal
            == {
                k: {j: v[j] for j in ("registers", "stack", "frame")}
                for k, v in result.items()
            },
            "flat reader mismatch",
        )
    else:
        try:
            elf.attributes(image)
        except ValueError as exc:
            need(
                str(exc) == "unverified CPU experiment (wrong text binding)",
                "foreign parser failure",
            )
        else:
            raise ValueError("unaccounted helper")
    return result


def section(name):
    need(
        type(name) is str and re.fullmatch(r"im_[a-z]{3,15}[0-9]{3}_[0-7]", name),
        "not a diagnostic member",
    )
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def entries(cube, ptx, plan):
    need(
        type(ptx) is bytes
        and 0 < len(ptx) <= 16 << 20
        and ptx.count(b".entry ") == 8
        and type(plan) is dict
        and set(plan) == set("01234567"),
        "wrong declarations",
    )
    targets = _attributes(cube)
    names = {section(e["name"]): k for k, e in plan.items()}
    need(
        set(targets) == set(names)
        and all(plan[k]["name"].endswith("_" + k) for k in plan),
        "different unit members",
    )
    result = {}
    for k, flags, index, words in im.device._sections(cube):
        if not k.startswith(".text."):
            continue
        need(
            k in targets
            and flags & 4
            and 0 < len(words) <= 65536
            and len(words) % 16 == 0,
            "wrong target extent",
        )
        arm = names[k]
        meta = targets[k]
        sig = im.device.signature(cube, k[6:], [8] * 6 + [4] * 3)
        declaration = im.entry(ptx, k)
        need(
            arm not in result
            and sig["name"] == k[6:]
            and sig["code"] == sha(words)
            and sig["registers"] == meta["registers"] == index >> 24
            and sig["extent"] == 60
            and sig["parameters"] == 9
            and declaration.startswith(b".entry " + k[6:].encode() + b"("),
            "wrong argument binding",
        )
        record = {
            **sig,
            **meta,
            "section": k,
            "unit": arm,
            "entry": sha(declaration),
            "bytes": len(words),
        }
        result[arm] = (record, words, declaration)
    need(len(result) == 8, "incomplete unit")
    return result


def verify_image(k, entries, stamp, record, raw):
    owner = stamp["source"][k]
    meta, body, ptx = entries[k]
    original, code, _ = entries[owner]
    step = record["step"]
    need(
        record["image"] == original
        and body == code
        and meta["code"] == sha(code) == original["code"]
        and all(
            meta[j] == original[j]
            for j in ("registers", "frame", "stack", "children", "bytes", "flat_unit")
        )
        and meta["entry"] == sha(ptx)
        and record["ticket"]["proof"] == sha(encode(original))
        and record["ticket"]["source"] == meta["code"]
        and record["seal"] == sha(encode(step))
        and step["stdout"] == sha(raw)
        and step["stderr"] == sha(b"")
        and step["status"] == 0
        and not step["children"]
        and step["tag"] == stamp["label"] + owner
        and 0 < step["elapsed_ns"] < record["end"] - record["ticket"]["start"],
        "record mismatch",
    )
    return census.original.listing(meta, raw)


def classify(meta, rows, baseline):
    report = structural.inspect(meta, rows, baseline)
    veto = report["resource_vetoes"]
    if not meta["flat_unit"]:
        veto.append("nonflat_unit")
    calls = []
    for name, start, n in meta["children"]:
        need(0 < start < start + n <= meta["bytes"], "incomplete helper")
        refs = [
            i
            for i, (_, op, words) in enumerate(rows)
            if op == "CALL.REL.NOINC" and words[-1] == hex(start)
        ]
        need(refs and all(16 * i < start for i in refs), "unreferenced helper")
        calls.append([name, len(refs)])
    if calls:
        veto.append("outlined")
    report.update(
        children=calls, physical_words=sha(encode(rows)), flat_unit=meta["flat_unit"]
    )
    return report
