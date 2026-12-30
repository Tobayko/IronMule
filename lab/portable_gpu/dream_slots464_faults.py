"""Fixed program mutations in the isolated SM86 reader's data, never device objects."""

from ironmule._experience_store import sha

from . import dream_pipeline446_faults as previous
from . import dream_slots464_trace as tr
from .dream_match import need

si = tr.si
BASE = "pj8p0"
AHEAD = "pj8p3"
BOTH = "pj8x4"
CARRY = "xj8p2"
MINUS = "sj8x4"


def positions(p, op):
    return [i for i, name in enumerate(p.entries) if name == op]


def probes(programs):
    def edit(name, arm, changes, expected, index=4):
        p = programs[arm]
        blob = previous._change(p, changes)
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

    def omit(name, arm, pos):
        return edit(name, arm, {pos: {0: si.OPS.index("Null")}}, "body-count")

    p = programs[BASE]
    copy = positions(p, "Copy")
    need(len(copy) == 8, "wrong direct cycle")
    n = copy[0]
    yield edit("address", BASE, {n: {-1: p.row(n)[-1] + 16}}, "weight-address")
    yield edit("issuer", BASE, {copy[4]: {1: si.INVERT + si.TRUE}}, "incomplete-group")
    y = positions(p, "Fill")[-1]
    yield edit("fill", BASE, {y: {6: p.row(y)[6] ^ si.INVERT}}, "zero-fill")
    fences = positions(p, "Fence")
    yield omit("visible", BASE, fences[0])
    yield omit("retired", BASE, fences[-1])
    waits = positions(p, "Wait")
    yield omit("secondwait", BASE, waits[1])
    commits = positions(p, "Commit")
    yield edit(
        "order",
        BASE,
        {waits[1]: {0: si.OPS.index("Commit")}, commits[1]: {0: si.OPS.index("Wait")}},
        "group-order",
    )
    yield edit(
        "depth", BASE, {p.leave: {1: p.row(p.leave)[1] ^ si.INVERT}}, "exit-depth"
    )
    yield edit("entry", BASE, {p.leave + 1: {-2: waits[1]}}, "outside-loop")
    route = positions(p, "Shuffle")
    yield edit("mask", BASE, {route[-1]: {-2: 15}}, "shuffle-mask")
    lane = next(p.row(i)[6] for i in route if p.row(i)[6] != p.row(route[0])[6])
    yield edit("supplier", BASE, {route[0]: {6: lane}}, "numeric", 0)
    widen = positions(p, "Extract")[-1]
    yield edit("half", BASE, {widen: {-2: p.row(widen)[-2] ^ 1}}, "numeric", 0)
    term = positions(p, "Fused")[0]
    yield edit("accumulator", BASE, {term: {7: si.ZERO}}, "numeric")
    store = positions(p, "Store")[0]
    yield edit("routing", BASE, {store: {-2: 4}}, "output-route")
    exponent = positions(p, "Exp")[0] - 1
    need(p.entries[exponent] == "Scale", "different activation route")
    yield edit("activation", BASE, {exponent: {6: si.ZERO}}, "exponent")

    z = programs[AHEAD]
    first = positions(z, "Copy")[0]
    span = tr.gen.path(AHEAD).local.span
    yield edit("slot", AHEAD, {first: {-2: z.row(first)[-2] + 4 * span}}, "issue-slot")
    guard = z.entries.index("Jump", z.begin)
    yield edit(
        "last", AHEAD, {guard: {1: z.row(guard)[1] ^ si.INVERT}}, "overlap-order"
    )

    z = programs[BOTH]
    panel = positions(z, "Fill")[1]
    yield edit("panel", BOTH, {panel: {-2: z.row(panel)[-2] + 16}}, "zero-fill")
    dots = positions(z, "Dot")
    other = next(i for i in reversed(dots) if z.row(i)[6] != z.row(dots[-1])[6])
    yield edit("operand", BOTH, {dots[-1]: {6: z.row(other)[6]}}, "numeric", 0)
    h = positions(z, "Header")[1]
    yield edit("header", BOTH, {h: {-2: z.row(h)[-2] + 16}}, "weight-address")
    g = z.entries.index("Jump", z.begin)
    yield edit("drain", BOTH, {g: {1: si.INVERT + si.TRUE}}, "issue")

    for arm, name in ((CARRY, "xor"), (MINUS, "minus")):
        z = programs[arm]
        pc = z.entries.index("Copy", z.begin)
        yield edit(name, arm, {pc: {-2: z.row(pc)[-2] + 16}}, "weight-producer")
