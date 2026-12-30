"""Exact SM86 treatment boundary for the unrolled and cursor programs."""

import struct
from collections import Counter

from ironmule._experience_store import sha

from . import dream_pipeline446_activity as contract
from . import dream_slots464_machine as body
from .dream_match import need

gen = body.gen
si = body.previous
ptx = contract.ptx


def period(arm):
    gen.ancestor(arm)
    return 2 if arm[0] == "p" else 1


class Decoder(si.Decoder):
    """Lower two uniform arithmetic sites, retaining one record per physical instruction.

    The constant at 0x190 is the 32-bit column count (argument six).
    Multiplying it by the 36 words per packed vector has the same low
    word for signed and unsigned sources. Both values are uniform in
    the block, so the existing per-thread Read and Product operations
    can model the result without a synthetic load from global memory.
    """

    def decode(self, ins):
        pred, op, args = ins
        if op not in ("ULDC", "UIMAD"):
            return super().decode(ins)
        need(not pred, "conditional uniform address")
        self.guard = si.TRUE
        if op == "ULDC":
            need(
                args == ["UR4", "c[0x0][0x190]"] and self.word(args[1]) == 348,
                "unrecognized uniform size",
            )
            self.put("Read", self.register(args[0], uniform=True), 348)
        else:
            need(args == ["UR4", "UR4", "0x24", "URZ"], "unrecognized uniform stride")
            self.put(
                "Product",
                self.register(args[0], uniform=True),
                self.word(args[1]),
                self.word(args[2]),
                self.word(args[3]),
            )


def decode(text, image, arm):
    """No executable opcode may silently become a marker or a no-op."""
    items = body.source.listing.parse(text, image, arm)
    decoder = Decoder(len(items), image["registers"])
    for i, ins in enumerate(items):
        try:
            decoder.decode(ins)
        except (ValueError, TypeError, IndexError) as exc:
            raise ValueError(f"unverified {arm} site {i} {ins}: {exc}") from exc
    entries = tuple(decoder.names)
    n = period(arm)
    need(entries.count("Escape") == 1, "missing exit")
    last = entries.index("Escape")

    def record(i):
        return si.INST.unpack(decoder.data[i])

    need(
        0 < last < len(entries) - 2
        and entries[last + 1] == "Jump"
        and record(last + 1)[1] == si.TRUE
        and record(last)[-2] == last + 2,
        "unexpected back edge",
    )
    first = record(last + 1)[-2]
    need(0 < first < last, "empty body")
    path = gen.path(arm)
    for op, times in (
        ("Header", 1),
        ("Wait", 1),
        ("Fence", 1 + int(path.final_fence)),
        ("Dot", 8),
        ("Matrix", 8),
        ("Shuffle", 16),
    ):
        need(
            entries.count(op) == entries[first:last].count(op) == times * n,
            "wrong loop shape " + op,
        )
    constants = tuple(decoder.constants)
    need(1 <= len(constants) < 256, "literal limit")
    layout = path.local
    h = si.ir.HEADER.pack(
        b"IM64",
        n,
        8,
        layout.pitch,
        layout.mask,
        layout.slots,
        path.allocation // 4,
        int(arm[-1]),
        len(entries),
        si.REGISTERS,
        len(constants),
    )
    blob = h + struct.pack(f"<{len(constants)}Q", *constants) + b"".join(decoder.data)
    return si.Program(blob, entries, constants, first, last)


def machine(raw, arm):
    stream = body.source.text(raw["sass-" + arm + ".z"], 512 << 10)
    image = body.source.get(raw, "asm-" + arm)["image"]
    return decode(stream, image, arm)


def masks(program, arm):
    """Predict per-site copy counts by ending each group at a commit."""
    return multiplicity(program, gen.path(arm), period(arm))


def multiplicity(program, plan, length):
    need(plan.local.width == 8 and length in (1, 2), "unsupported group cycle")
    loops = 8 // length
    commits = [i for i, op in enumerate(program.entries) if op == "Commit"]
    need(
        len(commits) == length + int(plan.prefetched)
        and sum(i < program.begin for i in commits) == int(plan.prefetched)
        and all(i < program.leave for i in commits),
        "unexpected copy epochs",
    )
    seen = set()
    counts = {}
    for ix, k in enumerate(commits):
        start = commits[ix - 1] + 1 if ix else 0
        block = [i for i in range(start, k) if program.entries[i] in ("Fill", "Copy")]
        need(
            len(block) == 5
            and sum(program.entries[i] == "Fill" for i in block) == 1
            and all((i < program.begin) == (k < program.begin) for i in block),
            "misbound epoch",
        )
        multiplicity = (
            1
            if k < program.begin
            else loops - int(plan.prefetched and k == commits[-1])
        )
        for i in [*block, k]:
            counts[i] = multiplicity
            seen.add(i)
    need(
        seen
        == {
            i for i, x in enumerate(program.entries) if x in ("Commit", "Fill", "Copy")
        },
        "uncommitted issue",
    )
    return counts


def activity(report, arm, p, expected):
    need(type(report) is bytes and len(report) == contract.extent(p), "invalid trace")
    entries = p.entries
    *values, mask = ptx.REPORT.unpack_from(report)
    stats = dict(zip(ptx.COUNTERS, values, strict=True))
    for k in ptx.COUNTERS[:-2]:
        if k != "payload_words":
            need(stats[k] == expected[k], "counter " + k)
    later = struct.unpack_from("<I", report, ptx.REPORT.size)[0]
    visits = list(contract.TRACE.iter_unpack(report[ptx.REPORT.size + 4 :]))
    chunk = period(arm)
    rounds = 8 // chunk
    blocks = stats["blocks"]
    loops = rounds * blocks
    need(stats["groups"] == blocks * 8 and blocks > 0, "empty groups")
    bits = int.from_bytes(mask, "little")
    need(
        bits == sum(1 << i for i, (_, n, _) in enumerate(visits) if n),
        "missing coverage",
    )
    need(
        sum(c for c, _, _ in visits) == stats["visits"]
        and sum(n for _, n, _ in visits) == stats["lane_steps"],
        "incomplete trace",
    )
    lanes = Counter()
    warps = Counter()
    active = Counter()
    copies = masks(p, arm)
    path = gen.path(arm)
    for i, (op, (count, n, w)) in enumerate(zip(entries, visits, strict=True)):
        limit = loops if p.begin <= i <= p.leave + 1 else blocks + stats["empty"]
        need(
            0 <= n <= w * 32 and w <= n and w <= 8 * count and count <= limit,
            "warp occupancy",
        )
        active[op] += int(n > 0)
        lanes[op] += n
        warps[op] += w
        if op in ("Matrix", "Shuffle", "Dot", "Header", "Wait", "Fence"):
            need(
                (count, n, w) == (loops, 256 * loops, 8 * loops),
                "nonuniform collective",
            )
        if i in copies:
            total = blocks * copies[i]
            pairs = (144, 5) if op == "Fill" else (256, 8)
            need(n == total * pairs[0] and w == total * pairs[1], "copy multiplicity")
    header = [i for i, v in enumerate(entries) if v == "Header"]
    waits = [i for i, v in enumerate(entries) if v == "Wait"]
    timing = [a > b for a, b in zip(header, waits, strict=True)]
    need(later == sum(timing) * loops, "inconsistent header placement")
    back = loops - blocks
    need(
        visits[p.leave] == (loops, blocks * 256, blocks * 8)
        and visits[p.leave + 1] == (back, back * 256, back * 8),
        "wrong period",
    )
    need(
        active["Fence"] == (1 + int(path.final_fence)) * chunk
        and active["Commit"] == chunk + int(path.prefetched)
        and active["Copy"] == 4 * active["Commit"]
        and active["Fill"] == active["Commit"]
        and active["Shuffle"] == 16 * chunk
        and active["Dot"] == active["Matrix"] == 8 * chunk
        and not active["Halt"],
        "unverified execution",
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
        "physical instruction transfer",
    )
    for op in ("Exp", "Denominator", "Reciprocal", "Store"):
        need(lanes[op] == stats["output_pairs"] and active[op] == 2, "activation route")
    delta = stats["payload_words"] - expected["payload_words"]
    need(delta >= 0 and delta % blocks == 0, "missing read or nonuniform excess")
    return {
        "stats": stats,
        "active_sites": bits.bit_count(),
        "inactive": len(entries) - bits.bit_count(),
        "issue_after_wait": timing,
        "late": later,
        "warp_sites": sum(warps.values()),
        "reduction": sum(t[2] for t in visits[p.begin : p.leave + 2]),
        "mask": sha(mask),
        "extra_words_per_cta": delta // blocks,
        "counts_passed": delta == 0,
        "timing": False,
    }
