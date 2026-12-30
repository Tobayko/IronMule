"""Translate three disjoint paths of the V631 bounded-row SM86 projection.

Inactive destinations become traps in the corresponding restricted view.
Every view remains within the original physical bounds. The barrier and
numeric checks apply in full to all three loops.
"""

import struct

from ironmule._experience_store import encode, sha

from . import dream_nibble517_image as image
from . import dream_nibble527_ir as core
from . import dream_tensor633_route as route
from .dream_match import need

si = core.si
old = core.old
KINDS = (*old.KINDS, "fold")
VIEW = {"single": 1028, "pair": 1034, "fold": 797}
LENGTH = {"single": 673, "pair": 673, "fold": 512}
EXCHANGE = {"single": (48, 104), "pair": (48, 104), "fold": (48, 72)}
TIMING = {"single": (25, 30), "pair": (24, 41), "fold": (28, 30)}
STOP = 41
ALTERNATE = 1033
WORDS = 2760
SASS = "f4f28bbe1568411e24d76632db67aa057246da590a3d7a013f2a0ae963f70067"


class Decoder(core.Decoder):
    def decode(self, ins):
        p, op, args = ins
        if op != "BRA" or p != "@!P1" or len(args) != 2:
            return super().decode(ins)
        target = si._hex(args[-1])
        need(
            len(self.data) == 53
            and args[0] == "P2"
            and target % 16 == 0
            and (self.count, target // 16)
            in ((VIEW["single"], 1027), (VIEW["fold"], 55)),
            "unknown width conjunction",
        )
        self.guard = si._pred("!P1")
        self.extended("JumpWhen", si._pred("P2"), imm=target // 16)


def instructions(meta, raw, record, receipt, ptx):
    full = route.full
    need(
        sha(raw) == SASS
        and sha(ptx) == full.ENTRY
        and meta == record["image"]
        and record["step"]["stdout"] == SASS
        and record["step"]["status"] == 0
        and meta["code"] == full.BODY
        and meta["entry"] == full.ENTRY
        and meta["registers"] == 118
        and meta["bytes"] == WORDS * 16
        and receipt["unit"] == full.WINNER
        and receipt["specializations"] == 128
        and receipt["executed"] is receipt["eligible"] is receipt["service"] is False,
        "unbound device listing",
    )
    need(
        all(
            receipt[k] == meta[k]
            for k in (
                "unit",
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
        "unrecognized bundle",
    )
    rows = image.listing(meta, raw)
    need(sha(encode(rows)) == full.WORDS, "old program")
    return rows


def view(all_rows, kind):
    need(type(kind) is str and kind in VIEW, "unverified mode")
    route.affine(all_rows)
    need(
        sha(encode(all_rows)) == route.full.WORDS
        and route.width(all_rows) == 2018
        and all_rows[STOP - 1] == ("@!P0", "BRA", [hex(16 * ALTERNATE)])
        and all_rows[ALTERNATE - 1] == ("", "EXIT", [""])
        and all_rows[2017] == ("", "EXIT", [""]),
        "unknown branches",
    )
    first = tuple(range(STOP))
    if kind == "pair":
        return first + tuple(range(STOP, ALTERNATE)) + (-1,)
    second = first + (-1,) + tuple(range(ALTERNATE, 1045))
    if kind == "single":
        return second + tuple(range(1045, 2018)) + (-2,)
    return second + (-2,) + tuple(range(2018, WORDS))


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
                elif kind == "single" and physical == 1044 and destination == 2018:
                    destination = -2
                need(destination in positions, "cross-view reference")
                a = [*a[:-1], hex(16 * positions[destination])]
            ins = pred, op, a
        try:
            decoder.decode(ins)
        except (ValueError, TypeError, IndexError) as error:
            raise ValueError(
                f"unverified {kind} instruction {physical} {ins[1]}"
            ) from error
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
        and last + 2 - first == LENGTH[kind]
        and len(ops) == VIEW[kind]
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
    need(
        core.INVERSE in literals
        and core.BAD not in literals
        and 0 < len(literals) < 255,
        "literal capacity",
    )
    header = si.ir.HEADER.pack(
        b"IF17",
        2,
        16 if paired else 8,
        32,
        7,
        1,
        4680,
        KINDS.index(kind),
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


PINS = {
    "single": "dbeff86f09dcca2b4c9f547d0af7ce0d9130ffcf7d7eed56fee706d95d523c5c",
    "pair": "dbb7180b915ddcddc9ca96861cc789620fe2713ce1db4ea0015bcd1736707a88",
    "fold": "caeb246cc5bf6860dd104c9bc6157fbbe138fb6e44d56322fb70b2b490f0766a",
}


def inspect(rows):
    mapped = {}
    need(
        len(rows) == WORDS and sha(encode(rows)) == route.full.WORDS, "foreign listing"
    )
    hits = [set() for _ in rows]
    for k in VIEW:
        page = translate(rows, k, 118)
        data = page.program
        ops = data.entries
        checks = core.changes(page)
        need(
            {x: len(v) for x, v in checks.items()}
            == {"low": 8, "high": 8, "inverse": 10, "exchange": 48, "upper_mask": 32},
            "different nibble proof",
        )
        h = [i for i, x in enumerate(ops) if x == "Header"]
        w = [i for i, x in enumerate(ops) if x == "Wait"]
        need(
            tuple(y - x for x, y in zip(h, w, strict=True)) == TIMING[k],
            "shifted header",
        )
        need(
            data.row(40)[-2] == (1033 if k == "pair" else 42)
            and ops[40] == "Jump"
            and data.row(40)[1] == si._pred("!P0"),
            "lost path decision",
        )
        if k != "pair":
            inst = data.row(53)
            need(
                ops[53] == "JumpWhen"
                and inst[1] == si._pred("!P1")
                and inst[4] == si._pred("P2")
                and inst[-2] == (55 if k == "fold" else 1027),
                "lost width decision",
            )
        for i, j in enumerate(page.physical):
            if j < 0:
                need(
                    ops[i] == "Halt"
                    and data.row(i)[1] == si.TRUE
                    and not any(data.row(i)[2:]),
                    "lost sentinel",
                )
            else:
                hits[j].add(k)
        need(
            all(p >= 0 or p in (-1, -2) for p in page.physical),
            "unbound physical index",
        )
        need(sha(page.program.code) == PINS[k], "unbound shadow image")
        mapped[k] = page
    for pos, got in enumerate(hits):
        want = (
            set(VIEW)
            if pos < 41
            else {"pair"}
            if pos < 1033
            else {"single", "fold"}
            if pos < 1045
            else {"single"}
            if pos < 2018
            else {"fold"}
        )
        need(got == want, "lost instruction")
    return mapped
