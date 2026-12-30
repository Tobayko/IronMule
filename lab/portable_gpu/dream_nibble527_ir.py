"""Decode the inspected SM86 instruction stream with separate A signedness.

The original decoder only accepts signed low A and does not have a
floating-point constant for the new scale. These are the only extensions.
"""

import struct

from ironmule._experience_store import sha

from . import dream_lanes505_ir as earlier
from . import dream_nibble517_gate as gate
from . import dream_nibble522_census as cert
from . import dream_nibble525_full as full
from .dream_match import need

si = earlier.si
old = earlier.old
KEY = "x_sg6"
SASS = "9668365b62f202eb82cc1c9bb7376dbe3374597ce42f29165bc17822b14d235b"
INVERSE = 0x3D800000
BAD = 0x3D000000


class Decoder(earlier.bridge.Decoder):
    def word(self, s, *, wide=False, fp=False):
        if fp and not wide and s == "0.0625":
            return self.lit(INVERSE)
        return super().word(s, wide=wide, fp=fp)

    def decode(self, ins):
        _, op, args = ins
        if not op.startswith("IMMA."):
            return super().decode(ins)
        gate.dot(ins)
        d, a, b, _ = args
        self.guard = si.TRUE
        self.put(
            "Dot",
            self.register(d, 4),
            self.register(a[:-4], 4),
            self.register(b[:-4], 2),
            imm=int(op == gate.HIGH),
        )


def instructions(a, raw, record, receipt):
    need(
        a.key == KEY
        and sha(raw) == SASS
        and receipt["unit"] == KEY
        and receipt["executed"] is False
        and receipt["service"] is False
        and receipt["specializations"] == 128
        and (receipt["code"], receipt["registers"]) == full.TARGETS[KEY]
        and receipt["frame"] == receipt["stack"] == 0
        and receipt["bytes"] == 1032 * 16,
        "unrecognized full kernel",
    )
    body = record["image"]
    need(
        all(
            body[k] == receipt[k]
            for k in (
                "name",
                "section",
                "code",
                "registers",
                "stack",
                "frame",
                "bytes",
                "extent",
                "parameters",
            )
        ),
        "unbound disassembly",
    )
    return cert.instructions(a, raw, body, record, False)


def changes(page):
    p = page.program
    n = len(p.entries)
    at = len(p.code) - n * si.INST.size
    slots = {"high": [], "low": [], "inverse": [], "exchange": [], "upper_mask": []}
    for i, op in enumerate(p.entries):
        parts = si.INST.unpack_from(p.code, at + i * si.INST.size)
        if op == "Dot":
            need(
                parts[-2] in (0, 1) and parts[1] == si.TRUE and not parts[-1],
                "wrong MMA form",
            )
            slots["high" if parts[-2] else "low"].append(i)
        elif op == "Scale" and parts[6] == si.REGISTERS + p.constants.index(INVERSE):
            need(
                parts[1] == si.TRUE and not parts[-2] and not parts[-1],
                "invalid adjustment",
            )
            slots["inverse"].append(i)
        elif op == "Shuffle":
            slots["exchange"].append(i)
        elif op == "Lop" and si.REGISTERS + p.constants.index(0xF0F0F0F0) in parts[5:8]:
            slots["upper_mask"].append(i)
    for indices in slots.values():
        need(
            indices and p.begin <= min(indices) <= max(indices) < p.leave,
            "mutation outside loop",
        )
    return slots


def standalone(a, raw, record, receipt):
    rows = instructions(a, raw, record, receipt)
    encoder = Decoder(len(rows), receipt["registers"])
    for i, ins in enumerate(rows):
        try:
            encoder.decode(ins)
        except (ValueError, TypeError, IndexError) as error:
            raise ValueError(
                f"unverified standalone instruction {i} {ins[1]}"
            ) from error
    ops = tuple(encoder.names)
    need(
        len(ops) == len(rows) == len(encoder.data) == 1032 and ops.count("Escape") == 1,
        "shape",
    )
    last = ops.index("Escape")
    jump = si.INST.unpack(encoder.data[last + 1])
    first = jump[-2]
    need(
        ops[last + 1] == "Jump"
        and jump[1] == si.TRUE
        and first > 0
        and last + 2 - first == 679
        and si.INST.unpack(encoder.data[last])[-2] == last + 2,
        "invalid reduction",
    )
    for op, n in (
        ("Dot", 16),
        ("Matrix", 16),
        ("Shuffle", 48),
        ("Extract", 104),
        ("Fence", 4),
        ("Wait", 2),
        ("Header", 2),
        ("Commit", 2),
        ("Fill", 2),
        ("Panel", 0),
        ("Copy", 8),
    ):
        need(ops.count(op) == ops[first:last].count(op) == n, "unverified issue: " + op)
    constants = tuple(encoder.constants)
    need(
        INVERSE in constants and BAD not in constants and 0 < len(constants) < 255,
        "absent inverse",
    )
    header = si.ir.HEADER.pack(
        b"IN27", 2, 8, 32, 7, 1, 4680, 0, len(rows), si.REGISTERS, len(constants)
    )
    code = (
        header + struct.pack(f"<{len(constants)}Q", *constants) + b"".join(encoder.data)
    )
    page = old.Page(
        "parent",
        si.Program(code, ops, constants, first, last),
        tuple(range(len(rows))),
        -1,
    )
    sites = changes(page)
    need(
        {k: len(v) for k, v in sites.items()}
        == {"low": 8, "high": 8, "inverse": 10, "exchange": 48, "upper_mask": 32},
        "lost intervention",
    )
    return page
