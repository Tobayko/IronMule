"""Independent counter expectations and bounded challenge for PTX simulation.

No host instruction count or interpreter time is a GPU observation.
Expected output is selected before execution and never mounted in a worker.
"""

import struct
from collections import Counter

from ironmule._experience_store import sha

from . import dream_pipeline445_ir as ir
from .dream_match import need

COUNTERS = [
    "cases",
    "blocks",
    "empty",
    "descriptors",
    "id_loads",
    "id_stores",
    "headers",
    "x_vectors",
    "y_vectors",
    "zero_fills",
    "groups",
    "waits",
    "fences",
    "matrices",
    "dots",
    "shuffles",
    "payload_words",
    "id_reads",
    "output_pairs",
    "leads",
    "factor_multiplies",
    "fmas",
    "carry_x",
    "carry_y",
    "carry_id",
    "carry_descriptor",
    "carry_output",
    "visits",
    "lane_steps",
]
REPORT = struct.Struct("<29Q512s")
LENGTHS = (2, 26, 55, 110, 149, 256, 37, 83, 205, 127, 244, 65)
PINS = {
    8: "85b966ac11b13208ccb6fcf30e2c8236c713e59b6c91d1f21dd9f9caa97e1405",
    16: "a38ba7b4586c19178873915a04ca36ad9deae329819748a25a3a01e6a8f2059e",
}


def fused(answer, width):
    """Select the second float of every frozen (split, fused) pair."""
    need(
        width in PINS and sha(answer) == PINS[width] and len(answer) % 8192 == 0,
        "oracle",
    )
    result = bytearray(len(answer) // 2)
    for i in range(4):
        result[i::4] = answer[i + 4 :: 8]
    return bytes(result)


def active(shapes, width):
    need(width in PINS and len(shapes) == 96, "cases")
    answer = []
    for i, (live, cols) in enumerate(shapes):
        need(type(live) is int and 1 <= live <= 8, "column count")
        base = list(range(8))
        shifted = [j + 1 + i % max(1, live - 1) for j in base]
        n = 1 + (7 - 3 * i) % 16
        need(cols == [x % live for x in (base + shifted)[:n]], "column mapping")
        answer.append(live if width == 8 else n)
    need(
        sum(answer) == (433 if width == 8 else 816)
        and set(answer) == set(range(1, width + 1)),
        "column coverage",
    )
    return answer


def partition(columns, index):
    need(type(index) is int and 0 <= index < 4 and len(columns) == 96, "partition")
    lo = index * 24
    return sum(columns[:lo]) * 4096, sum(columns[: lo + 24]) * 4096


def _carries(width, columns, index):
    """Recount low-word wraps using byte distances to the next 4 GiB."""
    result = [0] * 5

    def descriptor(seq, ntiles):
        return (0, ntiles - 1, (seq * 71 + 5) % ntiles, (seq * 71 + 5) % ntiles)[
            seq % 4
        ]

    for sample in range(index * 24, index * 24 + 24):
        live = columns[sample]
        count = 2384 if width == 16 else LENGTHS[sample % 12] * 8
        ntiles = count // width + 256
        result[3] += 512 * int(descriptor(sample * 8 + sample % 8, ntiles) >= 2)
        for block in range(8):
            seq = sample * 8 + block
            low = (0, count - live, (seq * 97 + 11) % (count - live + 1))[seq % 3]
            exp = (255, 0)[seq % 5] if seq % 5 < 2 else (103 * seq + 57) % 256
            result[0] += 128 * 8 * 10
            if exp == 0 and block == 0:
                # The only weight row that can reach a low address before
                # carrying in either bank is the first row of expert zero.
                for boundary in (16, 256):
                    for step in (0, 144):
                        result[0] -= 2 * int(step < boundary)
                        result[0] -= sum(
                            step + off < boundary for off in range(16, 144, 16)
                        )
            # The first slab alone can land in the last 272 bytes.
            result[1] += 16 * 9 * width
            result[1] -= sum(
                low * 144 + (v * 16 if v < 9 * live else 0) < 272
                for v in range(9 * width)
            )
            result[2] += sum(low + j >= 4 for j in range(live))
            result[3] += 768 * int(descriptor(seq, ntiles) >= 2)
            result[4] += 64 * (live - int(low + live == count and block < 4))
    return result


def expected(arm, columns, index):
    plan = ir.gen.path(arm)
    width = plan.local.width
    start, stop = partition(columns, index)
    live = (stop - start) // 4096
    cols = live * 8
    groups = 24 * 8 * 8
    tiles = 4 + width // 2
    answer = [
        24,
        192,
        24,
        (192 * 3 + 48) * 256,
        cols,
        cols,
        256 * groups,
        1024 * groups,
        18 * width * groups,
        18 * (width * groups - 8 * cols),
        groups,
        groups,
        (1 + int(plan.final_fence)) * groups,
        tiles * groups,
        width * groups,
        16 * groups,
        (1024 * tiles + 512 * width) * groups,
        64 * cols,
        64 * cols,
        int(plan.prefetched) * 7 * 192,
        1024 * width * groups,
        2048 * width * groups,
        *_carries(width, columns, index),
    ]
    return dict(zip(COUNTERS[:-2], answer, strict=True))


def inspect(output, arm, program, columns, index, reference):
    first, last = partition(columns, index)
    need(
        type(output) is bytes and len(output) == last - first + REPORT.size,
        "wrong extent",
    )
    body = output[: -REPORT.size]
    need(body == reference[first:last], "fused stream mismatch")
    *values, mask = REPORT.unpack_from(output, len(body))
    stats = dict(zip(COUNTERS, values, strict=True))
    bits = int.from_bytes(mask, "little")
    facts = evaluate(stats, bits, arm, program, columns, index)
    return {
        "stats": stats,
        "used": mask.hex(),
        "activity": facts,
        "observed": sha(body),
        "bytes": len(body),
    }


def evaluate(stats, bits, arm, program, columns, index):
    need(
        type(stats) is dict
        and set(stats) == set(COUNTERS)
        and all(type(v) is int and v >= 0 for v in stats.values()),
        "counters",
    )
    for k, v in expected(arm, columns, index).items():
        need(stats[k] == v, "counter " + k)
    need(type(bits) is int and 0 < bits < 1 << len(program.ops), "invalid activity")
    seen = Counter(op for i, op in enumerate(program.ops) if bits >> i & 1)
    static = Counter(program.ops)
    for op in (
        "Header",
        "Commit",
        "Wait",
        "Barrier",
        "Issue",
        "Fill",
        "Dot",
        "Matrix",
        "Shuffle",
        "Global",
    ):
        need(seen[op] == static[op] > 0, "missing " + op)
    path = ir.gen.path(arm)
    width = path.local.width
    need(
        not seen["Trap"]
        and seen["Ret"]
        and seen["Ex2"] == seen["Div"] == seen["Store"] == width // 4
        and seen["Fma"] == 8 * width
        and seen["Shuffle"] == 16
        and seen["Dot"] == width
        and seen["Matrix"] == 4 + width // 2
        and seen["Barrier"] == 1 + int(path.final_fence),
        "path",
    )
    need(
        192 * bits.bit_count() <= stats["visits"] <= 216 * 50000
        and stats["visits"] < stats["lane_steps"] <= 256 * stats["visits"],
        "execution limits",
    )
    return {
        "visited": bits.bit_count(),
        "inactive": len(program.ops) - bits.bit_count(),
        "guarded_ops": dict(seen),
    }


def perturb(program):
    """Integer-only counterexamples. No candidate or PTX source is edited."""
    ops = program.ops
    base = ir.HEADER.size + 8 * len(program.values)

    def row(i):
        return list(ir.INST.unpack_from(program.code, base + i * ir.INST.size))

    def change(n, pc, v, reason):
        start = base + pc * ir.INST.size
        raw = (
            program.code[:start]
            + ir.INST.pack(*v)
            + program.code[start + ir.INST.size :]
        )
        need(raw != program.code and len(raw) == len(program.code), "unchanged probe")
        return n, {"pc": pc, "reason": reason, "sha256": sha(raw)}, raw

    first = ops.index("Issue")
    second = ops.index("Issue", first + 1)
    v = row(second)
    v[3] = row(first)[3]
    yield change("copysource", second, v, "weight-address")
    pc = ops.index("Fill") - 1
    v = row(pc)
    need(ops[pc] == "Eq", "unknown fill predicate")
    v[0] = ir.OPS.index("Ne")
    yield change("inactive", pc, v, "zero-fill")
    pc = ops.index("Barrier")
    v = row(pc)
    v[:3] = [ir.OPS.index("Jump"), 0, 0]
    v[-1] = pc + 1
    yield change("nofence", pc, v, "visibility")
    pc = ops.index("Shuffle")
    v = row(pc)
    v[6] = v[5]
    yield change("mask", pc, v, "shuffle-mask")
    pc = ops.index("Dot")
    v = row(pc)
    v[6], v[7] = v[7], v[6]
    yield change("cross", pc, v, "fused stream mismatch")
    pc = ops.index("Store")
    v = row(pc)
    v[-1] += 4
    yield change("output", pc, v, "output-route")
    pc = ops.index("Fma")
    v = row(pc)
    v[3] = program.registers + program.values.index(0)
    yield change("rounding", pc, v, "fused stream mismatch")
    pc = ops.index("Ex2") - 1
    v = row(pc)
    need(ops[pc] == "FMul", "unknown guard")
    v[4] = program.registers + program.values.index(0x3F800000)
    yield change("logistic", pc, v, "exponent")
