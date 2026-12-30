"""Translate a bounded J16 SM86 listing and verify every physical visit."""

from __future__ import annotations

import struct
from collections import Counter

from ironmule import program_aliases as aliases
from ironmule._experience_store import encode, sha

from . import dream_fragments475_machine as body
from . import dream_slots464_trace as direct
from .dream_match import need

gen = body.gen
si = body.si
contract = direct.contract
ptx = contract.ptx
proof = body.authorized.proof
get = proof.get
same = proof.same


def period(k):
    return 1 + int(k in gen.ARMS and gen.flags(k)[1])


def ancestor(k):
    if k in gen.PARENTS:
        return k
    return gen.ancestor(k)


OPS = [*si.OPS, "Spill", "Reload"]
SPILL = "bj16p4"
SENTINEL = 0xFBC0
SIGNED = ("bj16x0", "wj16p0", "vj16p0", "wj16x0", "vj16x0")
LOCAL = "1e56a9d2a8c0efa3288bb7f8231c7f12941e71b1eed780828cfa06f35161c0d9"


class Decoder(direct.Decoder):
    """Bound the single private scalar and one signed fill address."""

    def decode(self, ins):
        pred, op, args = ins
        if op in ("STL", "LDL", "LDL.LU"):
            self.guard = si.TRUE
            need(not pred and len(args) == 2, "guarded spill")
            a, b = args
            if op == "STL":
                need((a, b) == ("[R1]", "R25"), "unknown spill")
                self.put("Map", 1, self.register(b))
                name = "Spill"
            else:
                need(b == "[R1]" and a in ("R69", "R9", "R5"), "unknown reload")
                self.put("Scalar", self.register(a), 1, aux=int(op == "LDL.LU"))
                name = "Reload"
            fields = list(si.INST.unpack(self.data[-1]))
            fields[0] = OPS.index(name)
            self.data[-1] = si.INST.pack(*fields)
            self.names[-1] = name
            return
        if any("+-" in v for v in args):
            need(
                op == "LDGSTS.E.BYPASS.128"
                and len(args) == 3
                and args[0] == "[R33+-0x440]"
                and "+-" not in args[1]
                and "+-" not in args[2],
                "unknown negative displacement",
            )
            super().decode((pred, op, ["[R33+0xfbc0]", *args[1:]]))
            need(
                self.names[-1] == "Fill"
                and si.INST.unpack(self.data[-1])[-2] == SENTINEL,
                "unknown signed fill",
            )
            return
        super().decode(ins)
        if self.names[-1] in ("Fill", "Copy"):
            need(
                si.INST.unpack(self.data[-1])[-2] < 49152,
                "out-of-range unsigned offset",
            )


def registers(items, program, limit):
    """Private loads/stores have the same register footprint as scalar shared ops.

    Project only the typed read and write sets. Keep distinct opcodes in
    the physical trace. No local transfer ever contributes to shared work.
    """
    from . import dream_fragments468_flow as liveness

    nodes = list(items)
    words = bytearray(program.code)
    names = list(program.entries)
    for i, op in enumerate(names):
        if op not in ("Spill", "Reload"):
            continue
        row = list(program.row(i))
        need(
            row[0] == OPS.index(op) and row[1] == si.TRUE and row[2] == 2,
            "wrong private transfer",
        )
        address = 4 if op == "Spill" else 5
        need(row[address] == 1, "unbound private pointer")
        n = "Map" if op == "Spill" else "Scalar"
        names[i] = n
        pred, _, args = nodes[i]
        nodes[i] = pred, "STS" if op == "Spill" else "LDS", args
        row[0] = si.OPS.index(n)
        pos = si.ir.HEADER.size + 8 * len(program.constants) + si.INST.size * i
        si.INST.pack_into(words, pos, *row)
    other = si.Program(
        bytes(words), tuple(names), program.constants, program.begin, program.leave
    )
    return liveness.analyze(nodes, other, limit)


def loops(program):
    found = []
    entries = program.entries
    for i, op in enumerate(entries):
        if op != "Escape":
            continue
        need(
            i + 2 < len(entries)
            and program.row(i)[-2] == i + 2
            and program.row(i)[1] not in (si.TRUE, si.TRUE + si.INVERT)
            and entries[i + 1] == "Jump"
            and program.row(i + 1)[1] == si.TRUE,
            "unpaired loop return",
        )
        begin = program.row(i + 1)[-2]
        need(0 < begin < i, "empty loop")
        found.append((begin, i))
    need(
        1 <= len(found) <= 2 and found[-1] == (program.begin, program.leave),
        "invalid reduction",
    )
    if len(found) == 2:
        a, b = found[0]
        need(program.begin < a < b + 1 < program.leave, "bad inner loop")
        need(
            not any(
                op
                in (
                    "Commit",
                    "Header",
                    "Wait",
                    "Fence",
                    "Copy",
                    "Fill",
                    "Jump",
                    "Mark",
                    "Join",
                    "Exit",
                )
                for op in entries[a:b]
            ),
            "split inner body",
        )
    return tuple(found)


def decode(items, registers, k):
    n = period(k)
    decoder = Decoder(len(items), registers)
    for i, ins in enumerate(items):
        try:
            decoder.decode(ins)
        except (ValueError, TypeError, IndexError) as e:
            raise ValueError(f"{k} site {i} {ins}: {e}") from e
    entries = tuple(decoder.names)
    need(
        len(entries) == len(items) and entries.count("Escape") == n,
        "unexpected loop count",
    )
    last = len(items) - 1 - entries[::-1].index("Escape")
    need(last + 2 < len(entries), "missing reduction exit")
    first = si.INST.unpack(decoder.data[last + 1])[-2]
    constants = tuple(decoder.constants)
    need(1 <= len(constants) < 256, "literal limit")
    path = gen.base.path(ancestor(k))
    loc = path.local
    h = si.ir.HEADER.pack(
        b"IM46" if n == 1 else b"IM75",
        n,
        16,
        loc.pitch,
        loc.mask,
        loc.slots,
        path.allocation // 4,
        int(k[-1]),
        len(entries),
        si.REGISTERS,
        len(constants),
    )
    code = h + struct.pack(f"<{len(constants)}Q", *constants) + b"".join(decoder.data)
    program = si.Program(code, entries, constants, first, last)
    need(
        entries.count("Spill") == int(k == SPILL)
        and entries.count("Reload") == 6 * int(k == SPILL),
        "private access",
    )
    need(
        sum(
            op == "Fill" and program.row(i)[-2] == SENTINEL
            for i, op in enumerate(entries)
        )
        == int(k in SIGNED),
        "signed offset",
    )
    if k == SPILL:
        need(
            items[0] == ("", "IMAD.MOV.U32", ["R1", "RZ", "RZ", "c[0x0][0x28]"])
            and items[4] == ("", "IADD3", ["R1", "R1", "-0x8", "RZ"])
            and entries.index("Spill") < first
            and entries.index("Reload") > last,
            "private lifetime",
        )
    frames = loops(program)
    a, b = frames[0]
    for op, count in (("Dot", 16), ("Matrix", 12), ("Shuffle", 16)):
        need(
            entries.count(op) == entries[a:b].count(op) == count // n,
            "unverified " + op,
        )
    for op, count in (("Header", 1), ("Wait", 1), ("Fence", 1 + int(path.final_fence))):
        need(entries.count(op) == entries[first:last].count(op) == count, "wrong " + op)
    need(
        sum(op == "Fused" for op in entries[a:b]) == 128 // n,
        "wrong accumulation count",
    )
    return program


def bundle(raw, k):
    response = get(raw, "asm-" + k)
    image = response["image"]
    stream = proof.text(raw["sass-" + k + ".z"], 512 << 10)
    if k in gen.PARENTS:
        need(sha(stream) == response["step"]["stdout"], "parent stream")
        items = si.listing.parse(stream, image, k)
    else:
        items = proof.bound_listing(stream, response, k)
    p = decode(items, image["registers"], k)
    if k in gen.PARENTS:
        need(p == si.decode(stream, image, k), "baseline disagreement")
    return p, items, image


def identities(raw, bundles):
    def row(k):
        p, _, image = bundles[k]
        spec = encode(
            [ancestor(k), image["registers"], image["bytes"], image["code"], p.report()]
        )
        return aliases.Program(k, p.code, spec)

    values = aliases.representatives(
        tuple(row(k) for k in gen.ARMS), controls=tuple(row(k) for k in gen.PARENTS)
    )
    seen = {}
    for k, owner in values.items():
        p, ops, info = bundles[k]
        source, items, other = bundles[owner]
        need(
            seen.setdefault(info["code"], k) == owner, "inconsistent binary equivalence"
        )
        need(
            p == source
            and ops == items
            and info["code"] == other["code"]
            and proof.text(raw["sass-" + k + ".z"], 512 << 10)
            == proof.text(raw["sass-" + owner + ".z"], 512 << 10),
            "alias mismatch",
        )
    return values


def activity(report, k, p, expected):
    need(
        type(report) is bytes and len(report) == contract.extent(p), "wrong trace size"
    )
    *values, mask = ptx.REPORT.unpack_from(report)
    stats = dict(zip(ptx.COUNTERS, values, strict=True))
    for key in ptx.COUNTERS[:-2]:
        if key != "payload_words":
            need(stats[key] == expected[key], "wrong " + key)
    later = struct.unpack_from("<I", report, ptx.REPORT.size)[0]
    visits = list(contract.TRACE.iter_unpack(report[ptx.REPORT.size + 4 :]))
    need(len(visits) == len(p.entries), "coverage span")
    bits = int.from_bytes(mask, "little")
    if k == "bj16p0":
        for site, name in ((810, "Scale"), (811, "Exp"), (821, "Store")):
            need(
                p.entries[site] == name and visits[site][1] > 0,
                "inactive targeted output path",
            )
    need(
        bits == sum(1 << i for i, (_, n, _) in enumerate(visits) if n),
        "missing coverage",
    )
    need(
        sum(v[0] for v in visits) == stats["visits"]
        and sum(v[1] for v in visits) == stats["lane_steps"],
        "incomplete trace",
    )
    entries = p.entries
    path = gen.base.path(ancestor(k))
    n = period(k)
    frames = loops(p)
    inside, end = frames[0]
    groups, blocks = stats["groups"], stats["blocks"]
    need(
        blocks > 0 and groups == 8 * blocks and len(frames) == n, "unverified workload"
    )
    lanes = Counter()
    active = Counter()
    for i, (op, (count, size, warps)) in enumerate(zip(entries, visits, strict=True)):
        repeats = n if inside <= i <= end + 1 else 1
        limit = (
            groups * repeats if p.begin <= i <= p.leave + 1 else blocks + stats["empty"]
        )
        need(
            count <= limit
            and 0 <= size <= warps * 32
            and warps <= 8 * count
            and warps <= size,
            "invalid occupancy",
        )
        active[op] += int(size > 0)
        lanes[op] += size
        if op in ("Matrix", "Shuffle", "Dot", "Header", "Wait", "Fence"):
            need(
                (count, size, warps) == (limit, limit * 256, limit * 8),
                "partial collective",
            )
        if op in ("Copy", "Fill", "Commit"):
            steps = blocks if i < p.begin else 7 * blocks if path.prefetched else groups
            a, b = (144, 5) if op == "Fill" else (256, 8)
            need((size, warps) == (steps * a, steps * b), "copy multiplicity")
    need(
        later == groups * int(entries.index("Header") > entries.index("Wait")),
        "header timing",
    )
    for start, leave in frames:
        outer = leave == p.leave
        steps = groups if outer else n * groups
        take = blocks if outer else groups
        jumps = steps - take
        need(
            visits[leave] == (steps, take * 256, take * 8)
            and visits[leave + 1] == (jumps, jumps * 256, jumps * 8)
            and visits[start][0] == steps,
            "wrong exit depth",
        )
    need(
        active["Fence"] == 1 + int(path.final_fence)
        and active["Commit"] == 1 + int(path.prefetched)
        and active["Copy"] == 4 * active["Commit"]
        and active["Fill"] == 2 * active["Commit"]
        and active["Shuffle"] == active["Dot"] == 16 // n
        and active["Matrix"] == 12 // n
        and not active["Halt"],
        "incomplete execution",
    )
    need(
        lanes["Exit"] == 256 * (blocks + stats["empty"])
        and lanes["Global"] == stats["descriptors"] + stats["id_loads"]
        and lanes["Map"] == stats["id_stores"]
        and lanes["Copy"] == stats["x_vectors"]
        and lanes["Fill"] == stats["y_vectors"]
        and lanes["Fused"] == stats["fmas"]
        and lanes["Scalar"] + 4 * lanes["Shared4"] + 4 * lanes["Matrix"]
        == stats["payload_words"] + stats["id_reads"]
        and lanes["Scale"] == stats["factor_multiplies"] + 3 * stats["output_pairs"],
        "instruction transfer",
    )
    for op in ("Exp", "Denominator", "Reciprocal", "Store"):
        need(
            lanes[op] == stats["output_pairs"] and active[op] == 4,
            "activation coverage",
        )
    need(
        lanes["Spill"] == int(k == SPILL) * 256 * blocks
        and ((k == SPILL) == bool(lanes["Reload"])),
        "lost local traffic",
    )
    surplus = stats["payload_words"] - expected["payload_words"]
    need(surplus >= 0 and surplus % blocks == 0, "missing read or nonuniform excess")
    if n == 1 and surplus == 0:
        ref = contract.activity(report, ancestor(k), p, expected)
        need(ref["active_warp_sites"] == sum(v[2] for v in visits), "baseline trace")
    return {
        "stats": stats,
        "observed_sites": bits.bit_count(),
        "inactive_sites": len(entries) - bits.bit_count(),
        "header_after_wait": later,
        "active_warp_sites": sum(v[2] for v in visits),
        "reduction_warp_sites": sum(v[2] for v in visits[p.begin : p.leave + 2]),
        "extra_words_per_cta": surplus // blocks,
        "counts_passed": surplus == 0 and k != SPILL,
        "private_stores": lanes["Spill"],
        "private_loads": lanes["Reload"],
        "mask": sha(mask),
        "effective_fences": stats["fences"],
        "staged": bool(stats["leads"]),
        "device_time": False,
    }
