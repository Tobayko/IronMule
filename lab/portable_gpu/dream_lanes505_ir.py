"""Inspect the two selected dispatch paths without executing CUDA code."""

import struct

from ironmule._experience_store import sha

from . import dream_lanes499_ir as bridge
from . import dream_lanes503_check as assess
from . import dream_lanes504_full as full
from .dream_match import need

elf = bridge.elf
old = bridge.old
si = bridge.si
TEXT = {
    "sgc": "09328b5ef55dde9d30c4b786f52099b5ebee97ed5f48d5568d851c764ba1057d",
    "ec": "60332f053378d16690195bb5ab6021c89d2939f391dac3ba63ccf8c2c7c32844",
}
EXCHANGE = {"parent": (48, 104), "single": (48, 104), "pair": (56, 92)}


def translate(all_rows, kind, registers):
    index = bridge.view(all_rows, kind)
    positions = {v: i for i, v in enumerate(index)}
    need(len(positions) == len(index), "duplicate physical index")
    decoder = bridge.Decoder(len(index), registers)
    for logical, physical in enumerate(index):
        if physical < 0:
            ins = old.prefix.TRAP
        else:
            pred, op, a = all_rows[physical]
            if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
                target = si._hex(a[-1])
                need(
                    target % 16 == 0 and target // 16 < len(all_rows),
                    "bad original edge",
                )
                destination = target // 16
                if (
                    kind == "pair"
                    and physical == bridge.STOP - 1
                    and destination == bridge.ALTERNATE
                ):
                    destination = -1
                need(destination in positions, "cross-view reference")
                a = [*a[:-1], hex(16 * positions[destination])]
            ins = pred, op, a
        decoder.decode(ins)
        need(len(decoder.names) == logical + 1, "missing physical instruction")
    ops = tuple(decoder.names)
    need(ops.count("Escape") == 1, "wrong reduction count")
    last = ops.index("Escape")
    jump = si.INST.unpack(decoder.data[last + 1])
    first = jump[-2]
    need(
        ops[last + 1] == "Jump"
        and jump[1] == si.TRUE
        and 0 < first < last
        and si.INST.unpack(decoder.data[last])[-2] == last + 2,
        "wrong loop shape",
    )
    paired = kind == "pair"
    for op, n in (
        ("Dot", 16),
        ("Matrix", 16),
        ("Shuffle", EXCHANGE[kind][0]),
        ("Extract", EXCHANGE[kind][1]),
        ("Fence", 4),
        ("Wait", 2),
        ("Header", 2),
        ("Commit", 2),
        ("Fill", 2),
        ("Panel", 2 if paired else 0),
        ("Copy", 4 if paired else 8),
    ):
        need(ops.count(op) == ops[first:last].count(op) == n, "unverified issue: " + op)
    literals = tuple(decoder.constants)
    need(0 < len(literals) < 256, "literal capacity")
    header = si.ir.HEADER.pack(
        b"IL05",
        2,
        16 if paired else 8,
        32,
        7,
        1,
        4680,
        old.KINDS.index(kind),
        len(index),
        si.REGISTERS,
        len(literals),
    )
    body = (
        header + struct.pack(f"<{len(literals)}Q", *literals) + b"".join(decoder.data)
    )
    return old.Page(
        kind, si.Program(body, ops, literals, first, last), index, positions.get(-1, -1)
    )


def unpack(arm, data, record):
    need(arm in TEXT and sha(data) == TEXT[arm], "wrong listing")
    meta = record["image"]
    need(
        (meta["code"], meta["registers"]) == full.TARGETS[arm]
        and meta["section"] == full.section(arm)
        and meta["unit"] == arm
        and meta["frame"] == meta["stack"] == 0,
        "wrong target",
    )
    tail = (data, meta, record["step"], record["seal"])
    if arm == "ec":
        return assess.parse(*tail)
    return elf.instructions(elf.design.channels.corpus()[arm], *tail)


def screens(streams):
    need(set(streams) == set(TEXT), "incomplete selection")
    result = {}
    for arm in TEXT:
        rows = unpack(arm, *streams[arm])
        for kind in old.KINDS[1:] if arm == "ec" else old.KINDS[:1]:
            page = translate(rows, kind, full.TARGETS[arm][1])
            ops = page.program.entries
            heads = [i for i, v in enumerate(ops) if v == "Header"]
            waits = [i for i, v in enumerate(ops) if v == "Wait"]
            need(
                len(heads) == len(waits) == 2
                and all(x < y for x, y in zip(heads, waits, strict=True)),
                "late headers",
            )
            result[kind] = page
    a, b = (set(result[k].physical) for k in old.KINDS[1:])
    need(
        a | b == set(range(bridge.WORDS)) | {-1}
        and a & b == set(range(bridge.STOP)) | {-1},
        "invalid dispatch join",
    )
    return result


def changed(page, site):
    """Single immediate intervention. The old 56-site coverage is path-specific."""
    need(page.kind in EXCHANGE and type(site) is int, "unexpected intervention")
    p = page.program
    base = len(p.code) - si.INST.size * len(p.entries)
    indices = tuple(i for i, op in enumerate(p.entries) if op == "Shuffle")
    need(
        base > 0
        and p.code[:4] == b"IL05"
        and len(indices) == EXCHANGE[page.kind][0]
        and -1 <= site < len(indices),
        "missing exchange",
    )
    result = bytearray(p.code)
    for i in indices if site == -1 else (indices[site],):
        offset = base + i * si.INST.size
        parts = list(si.INST.unpack_from(p.code, offset))
        need(
            parts[:4] == [si.OPS.index("Shuffle"), si.TRUE, 3, 0]
            and 0 <= parts[6] < 4
            and parts[-2:] == [0x1C1F, 0],
            "not a group broadcast",
        )
        parts[6] = (parts[6] + 1) % 4
        si.INST.pack_into(result, offset, *parts)
    return bytes(result)
