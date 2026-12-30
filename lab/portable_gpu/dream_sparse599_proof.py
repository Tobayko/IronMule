"""Independent, bounded checks of arithmetic and physical packet ownership.

Check the emitted integer statements, not just the generator's graph.
This is a proof about a restricted input grammar and its source wiring.
Actual device instruction selection and execution need separate evidence.
"""

import re
from collections import Counter

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import encode, sha

from . import dream_sparse599_integer as lower
from .dream_match import need


def integer(program, body):
    need(
        type(program) is warp.Program and type(body) is str and len(body) < 5000,
        "bad emitted arithmetic",
    )
    name = "599_" + program.key
    prefix, suffix = body.partition("    const int t0=")[::2]
    need(
        prefix.endswith("    const float2 meta=pair" + name + "(ds);\n") and suffix,
        "missing dot",
    )
    start = "    const int t0=" + suffix
    nodes, sep, ending = start.partition("    const int total=")
    need(
        sep
        and "    constexpr unsigned shift=4u*(g%2);\n" in prefix
        and prefix.count("unsigned shift") == 1,
        "missing packed shift",
    )
    dp = re.compile(
        r"dp" + name + r"\(\(([ab])\.([xyzw]) >> shift\) & 0x0f0f0f0fu, "
        r"([cd])\.([xyzw]), (0|t[0-9]+)\)"
    )
    live = {}
    peak = 0
    trace = []
    steps = nodes.splitlines()
    need(8 <= len(steps) <= 15, "wrong dot count")
    for at, line in enumerate(steps):
        head = f"    const int t{at}="
        need(line.startswith(head) and line.endswith(";"), "changed destination")
        expr = line[len(head) : -1]
        m = dp.fullmatch(expr)
        if m:
            x, y, z, t, prior = m.groups()
            need(
                ("ac" if x == "a" else "bd") == x + z and y == t,
                "mispaired signed word",
            )
            need(prior == "0" or prior in live, "missing or reused dot")
            previous, cost = (set(), 0) if prior == "0" else live.pop(prior)
            offset = 4 * ("xyzw".index(t) + (4 if z == "d" else 0))
            append = set(range(offset, offset + 4))
        else:
            parts = expr.split("+")
            need(
                len(parts) == 2
                and len(set(parts)) == 2
                and all(k in live for k in parts),
                "bad integer join",
            )
            previous, a = live.pop(parts[0])
            append, b = live.pop(parts[1])
            cost = max(a, b)
        need(not (previous & append), "repeated contribution")
        current = previous | append
        extent = [-15 * 128 * len(current), 15 * 127 * len(current)]
        need(-(2**24) < extent[0] < extent[1] < 2**24, "inexact int-to-float")
        live[f"t{at}"] = (current, cost + 1)
        trace.append([sorted(current), extent])
        peak = max(peak, len(live))
    tail = f"t{len(steps) - 1}"
    need(set(live) == {tail} and live[tail][0] == set(range(32)), "missing word")
    need(
        ending
        == tail
        + """;
    const float product=__fmul_rn(dm.x,meta.x);
    sum=__fmaf_rn(product,static_cast<float>(total),sum);
    return __fmaf_rn(dm.y,meta.y,sum);
}
""",
        "changed rounding",
    )
    a = program.reduction.cost
    need(
        (len(steps), live[tail][1], peak) == (a.sites, a.depth, a.live)
        and body == lower.core(program),
        "different source or dependency count",
    )
    return {
        "dependencies": sha(encode(trace)),
        "bounds": trace[-1][-1],
        "sites": len(steps),
        "depth": live[tail][1],
        "peak": peak,
    }


def packets(program, width):
    """Build the write list in thread order, then read the logical matrix."""
    need(
        type(program) is warp.Program and type(width) is int and width in (1, 2),
        "unsupported packet grid",
    )
    plan = program.workers
    addr = program.layout.slot
    mapping = {}
    seen = Counter()
    writers = []

    def record(row, packet):
        slot = addr(row, packet)
        need(0 <= slot < 1152 and slot not in mapping, "overlapping copy")
        mapping[slot] = (row, packet)
        writers.append(slot)

    for t in range(128):
        record(t, 0)
    for stage in range(4):
        for t in range(256):
            record((t + stage * 256) // 8, 1 + t % 8)
    need(
        set(mapping) == set(range(1152)) and 16 + 16 * len(mapping) <= 18720,
        "copy extent",
    )

    def independent(wave):
        # Four 32-bit banks per 16-byte request. The slab follows 4 words.
        need(
            sorted((4 + 4 * v + k) % 32 for v in wave for k in range(4))
            == list(range(32)),
            "shared bank collision",
        )

    for s in range(0, len(writers), 8):
        independent(writers[s : s + 8])
    reads = []
    outputs = []
    assignments = []
    physical = 128 // program.planes
    for s in range(0, 256, 8):
        col = s // physical
        group = []
        for t in range(s, s + 8):
            got = plan.outputs(t, width)
            expected = []
            if col < width:
                if program.planes == 1:
                    row = (t >> 5) % 4 * 16 + t % 16
                    expected = [row + (64 if t % 32 >= 16 else 0)]
                else:
                    expected = [t % 64, t % 64 + 64]
            need(
                [(v.column, v.physical) for v in got] == [(col, r) for r in expected],
                "wrong arithmetic owner",
            )
            group.append(expected)
            for x in got:
                need(
                    x.write == (x.physical < 64) and x.gate != x.write,
                    "wrong bank owner",
                )
                assignments.append([col, x.physical])
                if x.write:
                    peer = (
                        plan.outputs(t ^ 16, width)[0]
                        if program.planes == 1
                        else got[1]
                    )
                    need(
                        (peer.column, peer.physical, peer.gate)
                        == (col, x.physical + 64, True),
                        "swapped gate",
                    )
                    outputs.append((col, x.physical))
        for rows in zip(*group, strict=True):
            for packet in range(9):
                wave = [addr(r, packet) for r in rows]
                independent(wave)
                for r, slot in zip(rows, wave, strict=True):
                    need(mapping[slot] == (r, packet), "wrong packed data")
                    seen[slot] += 1
                reads.extend(wave)
    need(
        seen == Counter({i: width for i in range(1152)})
        and sorted(outputs) == [(c, r) for c in range(width) for r in range(64)],
        "invalid packed plane coverage",
    )
    need(plan.audit(width) == sha(encode(assignments)), "lane order changed")
    # Per expert, across all blocks and K, with an explicit destination
    # read only for an emitting lane. These are source byte requests.
    x = 16 * len(writers) * 64
    y = width * (physical // 32) * 18 * 16 * 64
    read_id = 4 * width * 8
    write_out = 4 * len(outputs) * 8
    bill = {
        "global_input": x + y + read_id + 8 * 256 * 12,
        "global_output": write_out,
        "shared_write": x + read_id,
        "shared_read": 16 * len(reads) * 64 + write_out,
        "activation": y,
        "weight": x,
    }
    need(plan.account(width) == bill, "source bill mismatch")
    return {
        "copy": sha(encode(writers)),
        "read": sha(encode(reads)),
        "stores": sha(encode(outputs)),
        "work": bill,
        "waves": (len(writers) + len(reads)) // 8,
        "slab_bytes": 16 + 16 * len(mapping),
    }


def prove():
    result = {}
    for p in warp.programs():
        result[p.key] = {
            "integer": integer(p, lower.core(p)),
            "widths": {str(w): packets(p, w) for w in (1, 2)},
        }
    need(
        len(result) == 8
        and len({row["integer"]["dependencies"] for row in result.values()}) == 2,
        "incomplete reduction panel",
    )
    return result
