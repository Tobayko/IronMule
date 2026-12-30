"""Fixed semantic perturbations of decoded instructions, never device objects."""

from ironmule._experience_store import sha

from . import dream_pipeline446_ir as si
from .dream_match import need

BASE = "j8p0"
AHEAD = "j8p3"
BOTH = "j16x4"


def _change(program, changes):
    code = bytearray(program.code)
    for i, updates in changes.items():
        fields = list(program.row(i))
        for index, value in updates.items():
            need(fields[index] != value, "no-op mutation")
            fields[index] = value
        offset = si.ir.HEADER.size + 8 * len(program.constants) + si.INST.size * i
        si.INST.pack_into(code, offset, *fields)
    return bytes(code)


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
    yield edit("visible", BASE, {fence: no}, "visibility")
    yield edit("retired", BASE, {p.entries.index("Fence", fence + 1): no}, "overwrite")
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
    lane = p.row(p.entries.index("Shuffle", shuffle + 1))[6]
    # The stress scale is uniform. Use the independent, nonuniform
    # challenge to expose a different but valid shuffle lane.
    yield edit("supplier", BASE, {shuffle: {6: lane}}, "numeric", 0)
    widen = at("Extract")
    yield edit("half", BASE, {widen: {-2: p.row(widen)[-2] ^ 1}}, "numeric", 0)
    yield edit("accumulator", BASE, {at("Fused"): {7: si.ZERO}}, "numeric")
    yield edit("routing", BASE, {at("Store"): {-2: 4}}, "output-route")
    yield edit("activation", BASE, {at("Exp") - 1: {6: si.ZERO}}, "exponent")
    z = programs[AHEAD]
    first = z.entries.index("Copy")
    yield edit(
        "slot",
        AHEAD,
        {first: {-2: z.row(first)[-2] + 4 * si.ir.gen.path(AHEAD).local.span}},
        "issue-slot",
    )
    guard = z.entries.index("Jump", z.begin)
    yield edit(
        "last", AHEAD, {guard: {1: z.row(guard)[1] ^ si.INVERT}}, "overlap-order"
    )
    z = programs[BOTH]
    panel = z.entries.index("Fill")
    yield edit("panel", BOTH, {panel + 1: {-2: z.row(panel)[-2]}}, "zero-fill")
    first = z.entries.index("Dot")
    second = z.entries.index("Dot", first + 1)
    yield edit("operand", BOTH, {second: {6: z.row(first)[6]}}, "numeric")
