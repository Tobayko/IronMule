"""Fixed semantic perturbations of decoded instructions, never device objects."""

from ironmule._experience_store import sha

from . import dream_fragments475_trace as tr
from .dream_match import need
from .dream_pipeline446_faults import _change

BASE = "bj16p0"
AHEAD = "bj16p4"
BOTH = "wj16x4"
WINDOW = "wj16p0"
si = tr.si


def probes(programs):
    def edit(name, arm, changes, expected, index=4):
        p = programs[arm]
        blob = _change(p, changes)
        return (
            name,
            {
                "arm": arm,
                "changed": sorted(changes),
                "sha256": sha(blob),
                "index": index,
                "same_opcodes": all(0 not in patch for patch in changes.values()),
                "reason": expected,
            },
            blob,
        )

    p = programs[BASE]

    def at(op):
        return p.entries.index(op)

    copy = at("Copy")
    yield edit("address", BASE, {copy: {-1: p.row(copy)[-1] + 16}}, "weight-address")
    yield edit("issuer", BASE, {copy: {1: si.INVERT + si.TRUE}}, "incomplete-group")
    y = at("Fill")
    yield edit("fill", BASE, {y: {6: p.row(y)[6] ^ si.INVERT}}, "zero-fill")
    no = {0: si.OPS.index("Null")}
    fence = at("Fence")
    yield edit("visible", BASE, {fence: no}, "body-count")
    yield edit("retired", BASE, {p.entries.index("Fence", fence + 1): no}, "body-count")
    yield edit(
        "order",
        BASE,
        {
            at("Wait"): {0: si.OPS.index("Commit")},
            at("Commit"): {0: si.OPS.index("Wait")},
        },
        "group-order",
    )
    yield edit(
        "depth", BASE, {p.leave: {1: p.row(p.leave)[1] ^ si.INVERT}}, "exit-depth"
    )
    shuffle = at("Shuffle")
    yield edit("mask", BASE, {shuffle: {-2: 15}}, "shuffle-mask")
    lane = next(
        p.row(i)[6]
        for i, v in enumerate(p.entries)
        if v == "Shuffle" and p.row(i)[6] != p.row(shuffle)[6]
    )
    # The stress scale is uniform. Use the independent, nonuniform
    # challenge to expose a different but valid shuffle lane.
    yield edit("supplier", BASE, {shuffle: {6: lane}}, "numeric", 0)
    widen = at("Extract")
    yield edit("half", BASE, {widen: {-2: p.row(widen)[-2] ^ 1}}, "numeric", 0)
    acc = next(
        i for i, v in enumerate(p.entries) if v == "Fused" and p.row(i)[7] != si.ZERO
    )
    yield edit("accumulator", BASE, {acc: {7: si.ZERO}}, "numeric")
    need(p.entries[727] == "Jump" and p.row(727)[-2] == 804, "wrong activation branch")
    dst = p.entries.index("Store", 804)
    expo = p.entries.index("Exp", 804)
    need((expo, dst) == (811, 821), "changed activation block")
    yield edit("routing", BASE, {dst: {-2: p.row(dst)[-2] + 4}}, "output-route")
    src = next(
        i
        for i in range(expo - 1, 0, -1)
        if p.entries[i] == "Scale" and p.row(i)[4] == p.row(expo)[5]
    )
    need(src == 810, "changed activation")
    yield edit("activation", BASE, {src: {6: si.ZERO}}, "exponent")
    z = programs[AHEAD]
    first = z.entries.index("Copy")
    yield edit(
        "slot",
        AHEAD,
        {first: {-2: z.row(first)[-2] + 4 * tr.gen.path(AHEAD).local.span}},
        "issue-slot",
    )
    guard = z.entries.index("Jump", z.begin)
    yield edit(
        "last", AHEAD, {guard: {1: z.row(guard)[1] ^ si.INVERT}}, "overlap-order"
    )
    z = programs[BOTH]
    panel = z.entries.index("Fill")
    yield edit("panel", BOTH, {panel: {-2: z.row(panel)[-2] + 16}}, "zero-fill")
    dots = [i for i, k in enumerate(z.entries) if k == "Dot"]
    target = dots[-1]
    src = next(i for i in reversed(dots) if z.row(i)[6] != z.row(target)[6])
    yield edit("operand", BOTH, {target: {6: z.row(src)[6]}}, "numeric", 0)
    h = z.entries.index("Header")
    yield edit("header", BOTH, {h: {-2: z.row(h)[-2] + 16}}, "weight-address")
    g = z.entries.index("Jump", z.begin)
    yield edit("drain", BOTH, {g: {1: si.INVERT + si.TRUE}}, "issue")
    v = programs[WINDOW]
    a, b = tr.loops(v)[0]
    need(v.entries[b + 1] == "Jump" and v.row(b + 1)[-2] == a, "wrong window target")
    first = v.entries.index("Matrix")
    half = v.entries.index("Extract", a)
    yield edit("selector", WINDOW, {half: {-2: v.row(half)[-2] ^ 1}}, "numeric", 0)
    yield edit("window", WINDOW, {b: {1: v.row(b)[1] ^ si.INVERT}}, "window-depth")
    yield edit("backedge", WINDOW, {b + 1: {-2: v.begin}}, "window-shape")
    yield edit("reentry", WINDOW, {b + 1: {-2: first + 1}}, "collective-outside")
    yield edit("matrix", WINDOW, {first: no}, "body-count")
