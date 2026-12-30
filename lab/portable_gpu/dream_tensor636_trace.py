"""Freeze a byte-level counter forecast before replaying the V632 image.

The earlier, audited calibration samples contribute control-flow shapes
only. Five carry counters always depend on the actual operands. The
reader's floating-point results must be checked against separate data.
"""

from collections import Counter

from ironmule import expert_compact_carry as carry
from ironmule._experience_store import encode, sha

from . import dream_lanes505_trace as layout
from . import dream_tensor622_trace as prior
from . import dream_tensor633_ir as ir
from .dream_match import need

codes = prior.codes
HEADER = layout.HEADER
SITE = layout.SITE
size = layout.size
path = prior.path
CALIBRATION = "5f36b80f99b0c6b08764026765ef9156309bec446cee2276d43a029551cdd792"
EMPTY = (0, 0, 0, 0)
FULL = (1, 256, 8, 8)


def check_images(current, control):
    need(set(current) == set(control) == set(ir.PINS), "incomplete image set")
    for mode, p in current.items():
        anchor = control[mode]
        a = anchor.program
        b = p.program
        need(
            p.kind == anchor.kind == mode
            and sha(a.code) == prior.ir.PINS[mode]
            and sha(b.code) == ir.PINS[mode],
            "unknown observer",
        )
        if mode == "pair":
            need(p == anchor, "altered paired image")
            continue
        step = 18 if mode == "single" else 0
        n = len(b.entries) - b.begin
        need(
            a.begin - step == b.begin
            and a.leave - step == b.leave
            and a.entries[a.begin : a.begin + n] == b.entries[b.begin :]
            and all(op == "Null" for op in a.entries[a.begin + n :]),
            "changed reduction or completion",
        )
        for t in (a, b):
            g = [
                (i, op, t.row(i)[1])
                for i, op in enumerate(t.entries[: t.begin])
                if i > 53 and t.row(i)[1] != ir.si.TRUE
            ]
            need(
                g
                == [
                    (54 if mode == "single" else 55, "Global", 320),
                    (t.begin - (3 if mode == "single" else 4), "Map", 320),
                ],
                "changed predicated operation",
            )
    return True


def shrink(mode, width, counters):
    """The cut is after the predicated read and before the ID store."""
    need(
        mode in ir.PINS and len(counters) == prior.ir.VIEW[mode],
        "wrong calibration size",
    )
    if mode == "single":
        need(counters[185:203] == [FULL if width else EMPTY] * 18, "nonuniform setup")
        return counters[:185] + counters[203:]
    if mode == "fold":
        need(counters[-6:] == [EMPTY] * 6, "live alignment")
        return counters[:-6]
    return counters


def signature(key, source):
    label, width, side = key
    mode = carry.mode(width, label == "legacy")
    need(
        type(side) is int
        and side in range(1 + int(width > 8))
        and (label == "legacy" or label == ("pair" if width > 8 else "single")),
        "unknown routing key",
    )
    head, tail = source
    need(
        type(head) is type(tail) is bytes and len(head) == codes.START, "bad signature"
    )
    before = head + bytes(codes.CARRIES.size) + tail
    prior.cost(before, prior.ir.VIEW[mode])
    *values, _, late = HEADER.unpack_from(before)
    cells = shrink(mode, width, list(SITE.iter_unpack(before[HEADER.size :])))
    need(len(cells) == ir.VIEW[mode] and not late, "unbound size")
    if mode == "single" and width:
        values[27] -= 18
        values[28] -= 18 * 256
    bits = sum(1 << j for j, t in enumerate(cells) if t[1])
    out = HEADER.pack(*values, bits.to_bytes(512, "little"), 0) + b"".join(
        SITE.pack(*t) for t in cells
    )
    prior.cost(out, ir.VIEW[mode])
    return out[: codes.START], out[codes.STOP :]


def catalogue(calibration, templates):
    need(
        sha(encode(calibration)) == CALIBRATION
        and not any(calibration[k] for k in ("device", "service", "grant")),
        "unrecognized controls",
    )
    rows = {tuple(x["key"]): (x["head"], x["tail"]) for x in calibration["signatures"]}
    need(
        len(rows) == len(templates) == 34 and set(rows) == set(templates), "bad census"
    )
    fresh = {}
    for key, pair in templates.items():
        need(tuple(map(sha, pair)) == rows[key], "stale control")
        fresh[key] = signature(key, pair)
    return fresh


def expected(table, case, index):
    count = 16 if case.width > 8 else 8
    need(type(index) is int and index in range(count), "tile range")
    key = (case.label(), case.width, index // 8)
    need(key in table, "unknown signature")
    head, tail = table[key]
    return head + codes.CARRIES.pack(*prior.carries(case, index)) + tail


def sample(page, case, index, probe, old, table):
    need(
        type(probe) is bytes
        and len(probe) == size(page)
        and probe == expected(table, case, index),
        "unexpected instruction counts",
    )
    v, _ = prior.check_header(case, index, probe[: HEADER.size], incumbent=False)
    prior.check_header(case, index, old[: HEADER.size], incumbent=True)
    total = prior.cost(probe, len(page.physical))
    p = page.program
    phases = [0, 0, 0]
    coverage = dots = 0
    for i, (ins, physical, count) in enumerate(
        zip(
            p.entries,
            page.physical,
            SITE.iter_unpack(probe[HEADER.size :]),
            strict=True,
        )
    ):
        visits, n, active, issued = count
        need(
            visits <= issued <= 8 * visits
            and active <= issued
            and active <= n <= 32 * active
            and (not visits or physical >= 0)
            and (not n or ins != "Halt"),
            "impossible activity",
        )
        if n:
            coverage |= 1 << i
        if ins == "Dot":
            dots += n
        at = 0 if i < p.begin else 1 if i <= p.leave + 1 else 2
        phases[at] += issued
        if at == 1 and case.width:
            need(
                (visits, issued) == ((3, 24) if i == p.leave + 1 else (4, 32)),
                "missing loop",
            )
    need(sum(phases) == total["issued"] and dots == v["dots"] * 256, "different issue")
    total.update(
        front=phases[0],
        loop=phases[1],
        tail=phases[2],
        mma=dots,
        fp32_fma=v["fmas"],
        outputs=v["outputs"],
    )
    return total, coverage


def audit(page, case, record, old, table):
    mode = path(case)
    ctrl = "pair" if mode == "pair" else "single"
    need(
        mode == page.kind
        and sha(page.program.code) == ir.PINS[mode]
        and type(record) is type(old) is bytes,
        "unverified mode",
    )
    n = 16 if mode == "pair" else 8
    a, b = size(page), HEADER.size + codes.SITES[ctrl] * SITE.size
    need(len(record) == n * a and len(old) == n * b, "partial record")
    summary, before = Counter(), Counter()
    coverage = 0
    known = {}
    for i in range(n):
        base = old[i * b : (i + 1) * b]
        fresh = record[i * a : (i + 1) * a]
        observed, mask = sample(page, case, i, fresh, base, table)
        summary.update(observed)
        before.update(prior.cost(base, codes.SITES[ctrl]))
        coverage |= mask
        key = case.label(), case.width, i // 8
        value = fresh[: codes.START], fresh[codes.STOP :]
        need(known.setdefault(key, value) == value, "inconsistent shape")
    diff = {k: summary[k] - v for k, v in before.items()}
    active = case.width > 0
    fold = mode == "fold"
    issued = (
        (-41216 if case.width == 1 else -42112)
        if fold
        else (-832 if active and mode == "single" else 0)
    )
    need(
        diff["global_input"] == diff["global_output"] == 0
        and diff["issued"] == issued
        and diff["shared_write"] == (-73728 if fold else 0)
        and diff["shared_read"] == (-524288 if fold else 0)
        and summary["outputs"] == 512 * case.width,
        "unpredicted transfer or work",
    )
    if fold:
        need(
            summary["loop"] == (512 * 32 - 8) * 8
            and summary["fp32_fma"] == 524288
            and summary["issued"] < min(151000, before["issued"]),
            "insufficient narrow reduction",
        )
    return (
        {"current": dict(summary), "before": dict(before), "change": diff},
        coverage,
        known,
    )
