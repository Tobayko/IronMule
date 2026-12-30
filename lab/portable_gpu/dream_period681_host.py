"""Bounded in-place transport, validated by independently prepared inverse inputs."""

from itertools import product

import numpy as np

from ironmule import expert_cycle_program as program
from ironmule._experience_store import encode, sha

from . import dream_stripes656_host as old
from .dream_match import need

PLAN = "ba7d03fe4a35e61c7ace0550a178842bb63760a42b725791ee120ff4b14d0a03"
DECISION = "6b979c30206167eb235bd0773400a31cc262e8af36c3387f26fbe6e5d00cea38"
PLANE = old.layout.PLANE
MAGIC = b"IMQ4K002"
SHADOW = old.SHADOW
LIMIT = old.LIMIT
REJECT = old.REJECT
WORDS = 1536
STEPS = WORDS // LIMIT


def layouts(decision):
    need(sha(encode(decision)) == DECISION, "wrong layout census")
    pair = program.period.choices()[:2]
    need(
        [v.wire() for v in pair] == decision["estimate"]["anchors"], "changed selection"
    )
    return pair


def emit(pair):
    need(type(pair) is tuple and pair == program.period.choices()[:2], "wrong programs")
    pre = old.PREFIX.replace(", dst[capacity*plane]", "")
    start = old.OPEN.replace("IMQ4K001", "IMQ4K002").replace(
        "const unsigned char *,unsigned char *", "unsigned char *"
    )
    end = old.CLOSE.replace("run(src+i,dst+i)", "run(src+i)").replace(
        "std::fwrite(dst,", "std::fwrite(src,"
    )
    code = [pre]
    for shape, reverse in product(pair, (False, True)):
        code.append(program.render(shape, reverse))
    code.append(start)
    for shape in pair:
        front, back = (program.label(shape, v) for v in (False, True))
        code.append(
            f'    if(!std::memcmp(header+32,"{shape.fingerprint}",64)) run=reverse ? {back} : {front};'
        )
    code.append(end)
    block = "\n".join(code).encode("ascii")
    need(
        len(block) < 16384
        and b"dst" not in block
        and block.count(b"tmp[16]") == 4
        and block.count(b"__builtin_memcpy(") == 40
        and block.count(b"src[capacity*plane]") == 1,
        "not an in-place plan",
    )
    return block


def wrap(form, reverse, data):
    need(
        type(form) is program.period.Period
        and form in program.period.choices()[:2]
        and type(reverse) is bool
        and type(data) is bytes
        and 0 < len(data) <= old.SIZE
        and len(data) % PLANE == 0,
        "bad input size",
    )
    return (
        old.FORMAT.pack(
            MAGIC,
            int(reverse),
            len(data) // PLANE,
            512,
            8,
            9,
            16,
            form.fingerprint.encode(),
        )
        + data
    )


def independent(form, data):
    """Derive both inverse inputs by slices. Never consult the generated schedule."""
    need(
        type(form) is program.period.Period
        and type(data) is bytes
        and 0 < len(data) <= old.SIZE
        and len(data) % PLANE == 0,
        "missing operands",
    )
    units = np.frombuffer(data, dtype="V16").reshape(-1, 18)
    if form.order == ("meta0", "meta1", "data0", "data1"):
        pages = units[:, :1], units[:, 9:10], units[:, 1:9], units[:, 10:]
    else:
        need(
            form.order == ("data0", "meta0", "meta1", "data1"),
            "no independent reference",
        )
        pages = units[:, 1:9], units[:, :1], units[:, 9:]
    return np.concatenate(pages, axis=1).tobytes()


def corrupt(form):
    packet = wrap(form, False, old.synthetic()[:PLANE])

    def wrong(offset, byte):
        need(packet[offset] != byte, "unchanged control")
        return packet[:offset] + bytes([byte]) + packet[offset + 1 :]

    return {
        "short": packet[:-1],
        "extra": packet + b"x",
        "version": wrong(7, 49),
        "signature": wrong(32, 0),
        "trailing": wrong(127, 255),
        "reverse": wrong(8, 2),
        "empty": wrong(12, 0),
        "over": wrong(12, 13),
        "endian": wrong(15, 1),
        "rows": wrong(16, 1),
        "depth": wrong(20, 4),
        "unit": wrong(24, 8),
        "width": wrong(28, 32),
    }


def jobs(pair, material, group):
    need(
        type(material) is bytes
        and len(material) == old.SIZE
        and type(group) is int
        and -1 <= group < STEPS,
        "incomplete cycle group",
    )
    cases = list(product(range(2), (False, True)))
    k = (group + 1) % 4
    for i, reverse in cases[k:] + cases[:k]:
        form = pair[i]
        packed = independent(form, material)
        source, target = (packed, material) if reverse else (material, packed)
        yield (
            f"cycle681p{group + 1:03}x{i}r{int(reverse)}",
            wrap(form, reverse, source),
            target,
        )


def adversaries(pair):
    for i, form in enumerate(pair):
        for name, packet in corrupt(form).items():
            yield f"cycle681negative{i}x{name}", packet, REJECT


def replay(pair, supplier):
    for i in range(-1, STEPS):
        inputs = old.synthetic() if i == -1 else supplier(i)
        yield from jobs(pair, inputs, i)
    yield from adversaries(pair)


def signature(request, expected):
    return {
        "inputs": sha(request),
        "output": sha(expected),
        "size": len(request),
        "bytes": len(expected),
    }


def schedule(pair, supplier):
    tickets = {}
    order = []
    for tag, q, r in replay(pair, supplier):
        need(tag not in tickets, "duplicate task")
        order.append(tag)
        tickets[tag] = signature(q, r)
    need(len(tickets) == 542, "incomplete program")
    return {"order": order, "schedule": tickets, "program": sha(emit(pair))}
