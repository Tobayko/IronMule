"""Independent SM86 workload, issue and address obligations.

Descriptor stress is a finite model of integer carries and guarded lane
masks. It is not representative runtime data. The old high-ID stress
includes synthetic dimensions outside the selected launch guard.
"""

import struct
import zlib
from collections import Counter

from ironmule._experience_store import sha

from . import dream_pipeline445_results as ptx
from . import dream_pipeline446_ir as si
from . import dream_warp436_delivery as stress
from .dream_match import need

gen = si.ir.gen
TRACE = struct.Struct("<III")


def descriptors(width):
    need(width in (8, 16), "unknown width")
    if width == 8:
        rows = [(*row, 1) for row in stress.base.cases()] + [
            (*row, 0) for row in stress.holdout()
        ]
        need(len(rows) == 108 and len(set(rows)) == 108, "lost J8 coverage")
        return rows
    rows = []
    for live in range(17):
        for j in range(6):
            n = 2384
            i = live * 6 + j
            room = n - live
            lo = (0, room, 1, room - 1, room // 2, (i * 101 + 203) % room)[j]
            block = (0, 404, (i * 73 + 17) % 405, (i * 41 + 35) % 405, 1, 403)[j]
            expert = (0, 255, 1, 254, (91 * i + 39) % 256, (35 * i + 1) % 256)[j]
            rows.append((n, live, lo, block, (i * 7 + 1) % 8, expert, 2 * (j % 2)))
    need(len(set(rows)) == 102, "wrong J16 coverage")
    return rows


def marker(width):
    rows = descriptors(width)
    blob = struct.pack("<4sI", b"AD46", len(rows)) + b"".join(
        struct.pack("<7I", *row) for row in rows
    )
    # The stress values are small integers. Evaluate the complete
    # 2048-element dot and the 64 subtracted scale offsets directly.
    answers = []
    for i, (_, live, _, _, block, _, _) in enumerate(rows):
        rows_x = [
            1 + (11 * (block * 64 + (t % 64) + (t // 64) * 512) + 4 * i) % 15
            for t in range(128)
        ]
        for col in range(live):
            answers.append(
                struct.pack(
                    "<128f", *(2048 * value * (col - 8) - 64 for value in rows_x)
                )
            )
    return blob, b"".join(answers)


def address_counts(arm):
    path = gen.path(arm)
    width = path.local.width
    rows = descriptors(width)
    blocks = sum(bool(x[1]) for x in rows)
    empty = len(rows) - blocks
    groups = blocks * 8
    cols = sum(x[1] for x in rows)
    tiles = 4 + width // 2
    count = [
        len(rows),
        blocks,
        empty,
        (3 * blocks + 2 * empty) * 256,
        cols,
        cols,
        groups * 256,
        groups * 1024,
        groups * width * 18,
        18 * (groups * width - 8 * cols),
        groups,
        groups,
        groups * (1 + int(path.final_fence)),
        groups * tiles,
        groups * width,
        16 * groups,
        groups * (1024 * tiles + 512 * width),
        64 * cols,
        64 * cols,
        int(path.prefetched) * 7 * blocks,
        1024 * width * groups,
        2048 * width * groups,
    ]
    x = y = ids = spec = out = 0
    for n, live, lo, bx, block, expert, _ in rows:
        spec += 256 * (2 + int(live > 0)) * int(bx >= 2)
        if not live:
            continue
        ids += sum(j + lo >= 4 for j in range(live))
        y += 16 * 9 * width - sum(
            (lo * 9 + (v if v < live * 9 else 0)) < 17 for v in range(9 * width)
        )
        x += 8 * 128 * 10
        if not (expert or block):
            x -= sum(
                int(144 * k < bound) * 2
                + sum(144 * k + 16 * j < bound for j in range(1, 9))
                for k in range(8)
                for bound in (16, 256)
            )
        # The extra ID families are checked before normalizing the output
        # address to reverse order for the shared numerical oracle.
        out += 64 * (live - int(lo + live == n and block < 4))
    return dict(zip(ptx.COUNTERS[:-2], [*count, x, y, ids, spec, out], strict=True))


def extent(program):
    return ptx.REPORT.size + 4 + TRACE.size * len(program.entries)


def inflate(data, limit):
    need(type(data) is bytes and 0 < len(data) <= limit * 2, "bad coverage payload")
    d = zlib.decompressobj()
    raw = d.decompress(data, limit + 1)
    need(
        d.eof and len(raw) == limit and not d.unused_data and not d.unconsumed_tail,
        "invalid coverage framing",
    )
    return raw


def activity(report, arm, program, expected):
    need(type(report) is bytes and len(report) == extent(program), "bad trace length")
    *values, mask = ptx.REPORT.unpack_from(report)
    stats = dict(zip(ptx.COUNTERS, values, strict=True))
    for k in ptx.COUNTERS[:-2]:
        need(stats[k] == expected[k], "SM86 counter " + k)
    header_late = struct.unpack_from("<I", report, ptx.REPORT.size)[0]
    entries = program.entries
    visits = list(TRACE.iter_unpack(report[ptx.REPORT.size + 4 :]))
    need(
        all(
            0 <= lanes <= warps * 32
            and warps <= 8 * count
            and warps <= lanes
            and count <= stats["blocks"] + stats["empty"]
            if i < program.begin
            else 0 <= lanes <= warps * 32
            and warps <= 8 * count
            and warps <= lanes
            and count <= stats["groups"]
            for i, (count, lanes, warps) in enumerate(visits)
        ),
        "impossible active mask",
    )
    bits = int.from_bytes(mask, "little")
    need(
        bits == sum(1 << i for i, (_, n, _) in enumerate(visits) if n),
        "missing instruction coverage",
    )
    need(
        sum(t[0] for t in visits) == stats["visits"]
        and sum(t[1] for t in visits) == stats["lane_steps"],
        "incomplete step count",
    )
    path = gen.path(arm)
    width = path.local.width
    groups = stats["groups"]
    blocks = stats["blocks"]
    lanes = Counter()
    warps = Counter()
    kinds = Counter()
    for i, (op, (visit, n, w)) in enumerate(zip(entries, visits, strict=True)):
        if n:
            kinds[op] += 1
        lanes[op] += n
        warps[op] += w
        if op in ("Matrix", "Shuffle", "Dot", "Header", "Wait", "Fence"):
            need(
                (visit, n, w) == (groups, groups * 256, groups * 8),
                "partial collective",
            )
        if op in ("Copy", "Fill", "Commit"):
            steps = (
                blocks
                if i < program.begin
                else 7 * blocks
                if path.prefetched
                else groups
            )
            pairs = (144, 5) if op == "Fill" else (256, 8)
            need(n == steps * pairs[0] and w == steps * pairs[1], "copy multiplicity")
    need(
        entries.count("Header") == entries.count("Wait") == 1
        and header_late
        == groups * int(entries.index("Header") > entries.index("Wait")),
        "independent load timing",
    )
    need(
        visits[program.leave] == (groups, blocks * 256, blocks * 8)
        and visits[program.leave + 1] == (7 * blocks, 7 * blocks * 256, 7 * blocks * 8),
        "wrong reduction depth",
    )
    need(
        kinds["Fence"] == 1 + int(path.final_fence)
        and kinds["Commit"] == 1 + int(path.prefetched)
        and kinds["Copy"] == 4 * kinds["Commit"]
        and kinds["Fill"] == width // 8 * kinds["Commit"]
        and kinds["Shuffle"] == 16
        and kinds["Dot"] == width
        and kinds["Matrix"] == 4 + width // 2
        and not kinds["Halt"],
        "unverified control",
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
            lanes[op] == stats["output_pairs"] and kinds[op] == width // 4,
            "SwiGLU coverage",
        )
    reduction = sum(w for _, _, w in visits[program.begin : program.leave + 2])
    return {
        "stats": stats,
        "observed_sites": bits.bit_count(),
        "inactive_sites": len(entries) - bits.bit_count(),
        "header_after_wait": header_late,
        "active_warp_sites": sum(warps.values()),
        "reduction_warp_sites": reduction,
        "output_lanes": lanes["Store"],
        "mask": sha(mask),
        "effective_fences": stats["fences"],
        "effective_groups": groups,
        "staged": bool(stats["leads"]),
        "device_time": False,
    }
