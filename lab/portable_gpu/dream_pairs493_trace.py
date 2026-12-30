"""Independent accounting for raw CPU SM86 traces, including predication."""

import struct
from collections import Counter

from ironmule._experience_store import sha

from . import dream_pairs493_ir as ir
from .dream_match import need

COUNTERS = [
    "cases",
    "blocks",
    "empty",
    "descriptors",
    "id_loads",
    "id_stores",
    "headers",
    "left",
    "right",
    "masked",
    "groups",
    "waits",
    "barriers",
    "tiles",
    "dots",
    "shuffles",
    "payload",
    "id_reads",
    "outputs",
    "ahead",
    "multiplies",
    "fmas",
    "carry_x",
    "carry_y",
    "carry_ids",
    "carry_descriptor",
    "carry_output",
    "visits",
    "lanes",
]
HEADER = struct.Struct("<29Q512sI")
SITE = struct.Struct("<4I")


def size(page):
    return HEADER.size + SITE.size * len(page.physical)


def contract(kind, case, index):
    width = case.width
    active = int(width > 0)
    paired = kind == "pair"
    right = 8 if paired else 0
    count = width if paired else min(8, width) if index < 8 else width - 8
    need(
        kind in ir.KINDS
        and (kind == "parent" or kind == ("pair" if width > 8 else "single"))
        and (not case.legacy or kind == "single")
        and 0 <= count <= 8 + right
        and 0 <= index < (16 if width > 8 else 8),
        "different CTA shape",
    )
    outputs = count * (32 if paired else 64)
    return {
        "cases": 1,
        "blocks": active,
        "empty": 1 - active,
        "descriptors": (2 + active + int(case.legacy and active)) * 256,
        "id_loads": count,
        "id_stores": count,
        "headers": 2048 * active,
        "left": (4096 if paired else 8192) * active,
        "right": 144 * (8 + right) * active,
        "masked": 144 * (8 + right - count) * active,
        "groups": 8 * active,
        "waits": 8 * active,
        "barriers": 16 * active,
        "tiles": 64 * active,
        "dots": 64 * active,
        "shuffles": 128 * active,
        "payload": 98304 * active,
        "id_reads": outputs,
        "outputs": outputs,
        "ahead": 0,
        "multiplies": 65536 * active,
        "fmas": 131072 * active,
    }


def _cta(page, case, index, raw):
    need(type(raw) is bytes and len(raw) == size(page), "wrong trace size")
    *values, mask, late = HEADER.unpack_from(raw)
    expected = contract(page.kind, case, index)
    totals = dict(zip(COUNTERS, values, strict=True))
    need(
        all(totals[k] == v for k, v in expected.items()) and not late,
        "unexpected instruction totals",
    )
    entries = page.program.entries
    p = page.program
    need(len(entries) == len(page.physical), "wrong page")
    visits = lanes = warps = issued = flags = 0
    active = Counter()
    enabled = Counter()
    costs = [0, 0, 0]
    group_work = Counter()
    retired = Counter()
    loop_work = Counter()
    need(0 < p.begin < p.leave < len(entries) - 1, "loop boundary")
    for pc, (nr, n, w, dispatch) in enumerate(SITE.iter_unpack(raw[HEADER.size :])):
        op = entries[pc]
        loop = p.begin <= pc <= p.leave + 1
        limit = (4 if loop else 1) if case.width else int(pc < 9)
        need(
            nr <= limit
            and nr <= dispatch <= nr * 8
            and w <= n <= w * 32
            and w <= dispatch
            and (not nr or page.physical[pc] >= 0)
            and (op != "Halt" or n == 0),
            "unbound instruction execution",
        )
        if op in ("Matrix", "Shuffle", "Dot", "Header", "Wait", "Fence", "Commit"):
            need(
                (nr, n, w, dispatch)
                == ((4, 1024, 32, 32) if case.width else (0, 0, 0, 0))
                and loop,
                "collective mismatch",
            )
        if op in ("Copy", "Fill", "Panel"):
            predicated = op != "Copy"
            need(
                loop
                and (nr, n, w, dispatch)
                == (
                    (4, 576 if predicated else 1024, 20 if predicated else 32, 32)
                    if case.width
                    else (0, 0, 0, 0)
                ),
                "different copy mask",
            )
        if case.width and pc in (p.leave, p.leave + 1):
            required = (4, 256, 8, 32) if pc == p.leave else (3, 768, 24, 24)
            need((nr, n, w, dispatch) == required, "different back edge")
        if n:
            flags |= 1 << pc
        active[op] += n
        enabled[op] += w
        group_work[op] += dispatch
        if w:
            retired[op] += w
        if loop:
            loop_work[op] += dispatch
        visits += nr
        lanes += n
        warps += w
        issued += dispatch
        costs[1 if loop else 0 if pc < p.begin else 2] += dispatch
    need(
        flags == int.from_bytes(mask, "little")
        and totals["visits"] == visits
        and totals["lanes"] == lanes
        and sum(costs) == issued
        and sum(enabled.values()) == warps
        and sum(loop_work.values()) == costs[1],
        "missing dynamic coverage",
    )
    need(
        active["Exit"] == 256
        and active["Global"] + active["Strong"]
        == totals["descriptors"] + totals["id_loads"]
        and active["Map"] == totals["id_stores"]
        and active["Copy"] == totals["left"]
        and active["Fill"] + active["Panel"] == totals["right"]
        and active["Header"] == totals["headers"]
        and active["Fused"] == totals["fmas"]
        and active["Scalar"] + 4 * (active["Shared4"] + active["Matrix"])
        == totals["payload"] + totals["id_reads"]
        and active["Scale"] == totals["multiplies"] + 3 * totals["outputs"]
        and active["Strong"] == 256 * int(case.legacy and case.width > 0),
        "unmatched operand",
    )
    need(
        all(
            active[name] == totals["outputs"]
            for name in ("Exp", "Denominator", "Reciprocal", "Store")
        ),
        "unmatched activation",
    )
    if not case.width:
        need(
            (visits, lanes, warps, issued) == (9, 2304, 72, 72), "different empty work"
        )
    read = 4 * (totals["descriptors"] + totals["id_loads"]) + 16 * (
        totals["headers"] + totals["left"] + totals["right"] - totals["masked"]
    )
    return (
        {
            "global_input": read,
            "global_output": 4 * totals["outputs"],
            "shared_write": 4 * totals["id_stores"]
            + 16 * (totals["left"] + totals["right"]),
            "shared_read": 4 * (totals["payload"] + totals["id_reads"]),
            "front": costs[0],
            "loop": costs[1],
            "tail": costs[2],
            "issued": issued,
            "enabled": warps,
            "lanes": lanes,
            "mma": active["Dot"],
            "fp32_fma": totals["fmas"],
            "outputs": totals["outputs"],
        },
        +group_work,
        +loop_work,
        +retired,
        flags,
    )


def report(page, cases, answers, raw):
    """Keep inactive, issued and enabled instructions separate from wall time."""
    need(
        type(raw) is bytes and 0 < len(cases) <= 12 and len(cases) == len(answers),
        "incomplete cases",
    )
    at = 0
    rows = []
    flags = 0
    digest = []
    for case, truth in zip(cases, answers, strict=True):
        need(
            type(truth) is bytes and len(truth) == case.width * 4096,
            "wrong expected response",
        )
        results = Counter()
        all_sites = Counter()
        main = Counter()
        actual = Counter()
        for index in range(16 if case.width > 8 else 8):
            stop = at + size(page)
            done, counts, loops, active, mask = _cta(page, case, index, raw[at:stop])
            results.update(done)
            all_sites.update(counts)
            main.update(loops)
            actual.update(active)
            flags |= mask
            at = stop
        need(
            results["outputs"] == case.width * 512
            and sum(main.values()) == results["loop"]
            and sum(actual.values()) == results["enabled"]
            and sum(all_sites.values()) == results["issued"],
            "invalid block coverage",
        )
        answer = raw[at : at + len(truth)]
        need(answer == truth, "preactivation mismatch")
        digest.append(sha(answer))
        at += len(truth)
        rows.append(
            {
                "sample": case.info(),
                "summary": dict(results),
                "issues": dict(all_sites),
                "reduction": dict(main),
                "enabled": dict(actual),
            }
        )
    need(len(raw) == at, "unexpected output tail")
    return {
        "rows": rows,
        "answers": digest,
        "mask": hex(flags),
        "input": sha(raw),
        "bytes": len(raw),
        "measured": False,
    }
