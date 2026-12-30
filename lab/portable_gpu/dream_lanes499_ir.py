"""Decode two frozen full SM86 binaries for an isolated CPU interpreter."""

import struct

from ironmule._experience_store import encode, sha

from . import dream_lanes497_elf as elf
from . import dream_lanes498_full as full
from . import dream_pairs493_ir as old
from .dream_match import need

si = old.si
SEAL = "a435fc24cd7ce45223e8b375e6004442923f84a3c21b9c4cee57765416b65519"
TEXT = {
    "sgb": "eb1a091f6496620343d6eefefc2dbcf5a87f87cfc71e1333600d798905f049d6",
    "pgb": "a03e1c1851787ba950996894f95b021279630f6eda59fa3691c2a9a89be4c011",
}
STOP = 41
ALTERNATE = 1067
WORDS = 2112


class Decoder(old.Decoder):
    def decode(self, ins):
        p, op, args = ins
        if op != "SHFL.IDX":
            return super().decode(ins)
        flag, d, value, idx, clamp = args
        need(
            not p
            and flag == "PT"
            and clamp == "0x1c1f"
            and idx in ("RZ", "0x1", "0x2", "0x3"),
            "invalid subwarp exchange",
        )
        self.guard = si.TRUE
        self.put(
            "Shuffle",
            self.register(d),
            self.register(value),
            0 if idx == "RZ" else int(idx, 16),
            imm=0x1C1F,
        )


def view(all_rows, kind):
    need(type(kind) is str and kind in old.KINDS, "unknown view")
    if kind == "parent":
        need(len(all_rows) == 1056, "different parent")
        return tuple(range(len(all_rows)))
    scope = old.prefix.decode(all_rows)
    need(
        len(all_rows) == WORDS
        and len(scope.operations) == STOP
        and all_rows[STOP - 1] == ("@!P0", "BRA", [hex(16 * ALTERNATE)])
        and all_rows[ALTERNATE - 1] == ("", "EXIT", [""]),
        "changed dispatch boundary",
    )
    front = list(range(STOP))
    return tuple(
        front
        + (
            [-1] + list(range(ALTERNATE, WORDS))
            if kind == "single"
            else list(range(STOP, ALTERNATE)) + [-1]
        )
    )


def translate(all_rows, kind, registers):
    index = view(all_rows, kind)
    positions = {v: i for i, v in enumerate(index)}
    need(len(positions) == len(index), "duplicate physical index")
    decoder = Decoder(len(index), registers)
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
                if kind == "pair" and physical == STOP - 1 and destination == ALTERNATE:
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
        ("Shuffle", 56),
        ("Extract", 92),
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
        b"IM99",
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


def pages(receipt, streams):
    need(
        sha(encode(receipt)) == SEAL and set(streams) == set(TEXT),
        "unverified full build",
    )
    result = {}
    for arm, pin in TEXT.items():
        data, info = streams[arm]
        meta = info["image"]
        proof = receipt["receipts"][arm]
        need(
            sha(data) == pin
            and proof["code"] == meta["code"] == full.SURVIVORS[arm][0]
            and proof["registers"] == meta["registers"] == full.SURVIVORS[arm][1],
            "unverified instruction listing",
        )
        lines = elf.instructions(
            elf.design.channels.corpus()[arm], data, meta, info["step"], info["seal"]
        )
        for kind in old.KINDS[1:] if arm == "pgb" else old.KINDS[:1]:
            result[kind] = translate(lines, kind, meta["registers"])
    a, b = (set(result[k].physical) for k in old.KINDS[1:])
    need(
        a | b == set(range(WORDS)) | {-1} and a & b == set(range(STOP)) | {-1},
        "invalid dispatch join",
    )
    return result
