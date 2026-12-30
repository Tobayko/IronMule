"""Validate the isolated native CPU study before any labels are released."""

from struct import Struct, pack

from ironmule._experience_store import encode, sha

from . import dream_packed308 as gen
from . import dream_vertical300 as check
from .dream_match import need

PLAN = "558e62a0b7e243b76ab426eef9e3b21aaf151f6a7b88c36456bec41f7fb8a96d"
META = Struct("<5i32s32s32s32s32s")
ROW = check.ROW
CPU = check.CPU
ROUNDS = gen.ROUNDS
PARTS = range(gen.SECTIONS)


def schedule(trial, part):
    need(
        type(trial) is int
        and trial in (0, *ROUNDS)
        and type(part) is int
        and part in PARTS,
        "unplanned pass",
    )
    for pos in range(32):
        i = part + 4 * ((pos * 5 + 13 * trial) % 32)
        for arm in range(8):
            yield i, arm, -1, -1, -1, arm
        if not trial:
            continue
        arms = tuple(range(1, 8))
        take = (trial + i) % 7
        first = (trial + i) % 2
        for arm in arms[take:] + arms[:take]:
            for order in (first, 1 - first):
                for step, label in enumerate(check.ORDERS[order]):
                    yield (
                        i,
                        arm,
                        order,
                        step,
                        check.ORDERS[0].index(label),
                        arm if label == "B" else 0,
                    )


def parse(payload, book, trial, part):
    expected = tuple(schedule(trial, part))
    n = 32 * (50 if trial else 8)
    need(
        sha(encode(book) + b"\n") == gen.BOOK
        and type(payload) is bytes
        and len(expected) == n
        and len(payload) == 24 + 384 + 32 * META.size + n * ROW.size + 12
        and payload[:24] == b"IM308v1\n" + pack("<4i", trial, part, int(not trial), CPU)
        and payload[-12:] == pack("<3i", n, 308, CPU),
        "record envelope",
    )
    banks = b"".join(
        bytes.fromhex(d[k]) for d in book["weights"] for k in ("raw", "packed")
    )
    need(payload[24:408] == banks, "weights, projection or native layout changed")
    hashes = {}
    cursor = 408
    for i in range(part, gen.data.PANEL, 4):
        row = book["inputs"][i]
        entry = META.unpack_from(payload, cursor)
        cursor += META.size
        packets = sum(
            len(gen.baseline.groups(k, 3)) * num for k, num in row["frequency"]
        )
        need(
            entry[:5] == (i, row["projection"], row["tokens"], packets, CPU),
            "input or count",
        )
        need(
            [v.hex() for v in entry[5:9]]
            == [row[k] for k in ("ids", "fp32", "quantized", "sample")],
            "routing, FP32, Q8_K or independent sample mismatch",
        )
        hashes[i] = (packets, entry[-1].hex())
    need(len({h for _, h in hashes.values()}) == 32, "output alias")
    raw = {}
    for serial, (i, arm, order, step, role, variant) in enumerate(expected):
        row = book["inputs"][i]
        packets, target = hashes[i]
        entry = ROW.unpack_from(payload, cursor)
        cursor += ROW.size
        need(
            entry[:12]
            == (
                serial,
                i,
                row["tokens"],
                row["projection"],
                arm,
                order,
                step,
                role,
                variant,
                packets,
                CPU,
                CPU,
            ),
            "dispatch, order or chip mismatch",
        )
        wall, thread, out = entry[12:]
        need(out.hex() == target, "output changed")
        check.clocks(trial if order >= 0 else 0, wall, thread)
        if order >= 0:
            key = i, arm, order, role
            need(key not in raw, "duplicate time")
            raw[key] = (wall, thread)
    need(
        cursor == len(payload) - 12 and len(raw) == (32 * 42 if trial else 0),
        "missing observation",
    )
    return raw, {str(i): output for i, (_, output) in hashes.items()}


def validate(plan, book, image, record, packet, blob, trial, part):
    need(sha(encode(plan) + b"\n") == PLAN and image["plan"] == PLAN, "unknown binary")
    raw = check.unseal(blob)
    tag = f"q309r{trial}s{part}"
    command = plan["commands"]["native" if trial else "check"][-1] + [
        str(trial),
        str(part),
    ]
    check.monitor(record["stage"], packet, command, tag, raw)
    need(
        encode(record)
        == encode(
            {
                "trial": trial,
                "part": part,
                "binary": image["binary"],
                "plan": PLAN,
                "schedule": sha(encode(list(schedule(trial, part)))),
                "stage": record["stage"],
            }
        ),
        "unplanned invocation",
    )
    times, digests = parse(raw, book, trial, part)
    need(
        sum(w for w, _ in times.values()) < record["stage"]["elapsed_ns"],
        "overlapping intervals",
    )
    return times, digests
