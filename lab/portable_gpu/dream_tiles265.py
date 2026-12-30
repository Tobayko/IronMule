"""Refuse incomplete, mistimed or mislabeled CPU interventions before any analysis."""

from struct import Struct, pack
from zlib import decompressobj

from ironmule._experience_store import encode, sha

from . import dream_packet214_worker as monitor
from . import dream_tiles264 as generator
from .dream_match import need

ROW = Struct("<12i2Q32s")
PANELS = generator.panels.COUNT
ARMS = ("A", "P", "K", "PK")
ORDERS = ("A B AA", "B A AA")
CLOCKS = ("wall", "thread")
ROUNDS = (1, 2, 3)


def schedule(trial):
    need(type(trial) is int and trial in (0, *ROUNDS), "unexpected trial")
    for pos in range(PANELS):
        i = (13 * trial + (1, 1, 7, 11)[trial] * pos) % PANELS
        for arm in range(4):
            yield i, arm, -1, -1, -1, arm
        if trial:
            arms = (1, 2, 3)
            start = (trial + pos) % 3
            for arm in arms[start:] + arms[:start]:
                first = (trial + pos) % 2
                for order in (first, 1 - first):
                    for step, label in enumerate(ORDERS[order].split()):
                        role = ("A", "B", "AA").index(label)
                        yield i, arm, order, step, role, arm if role == 1 else 0


def parse(payload, book, trial, cpu):
    contract = list(schedule(trial))
    n = PANELS * (22 if trial else 4)
    need(
        type(payload) is bytes
        and type(cpu) is int
        and 0 <= cpu < 4096
        and len(book["panels"]) == PANELS
        and len(contract) == n
        and len(payload) == 24 + ROW.size * n
        and payload[:16] == b"IMT264.\n" + pack("<ii", trial, int(not trial))
        and payload[-8:] == pack("<ii", n, 264),
        "incomplete CPU recording",
    )
    result = {}
    for call, (i, arm, order, step, role, variant) in enumerate(contract):
        row = book["panels"][i]
        args = ROW.unpack_from(payload, 16 + call * ROW.size)
        count = row["tiles"] - row["pairs"] * (variant % 2)
        need(
            args[:12]
            == (
                call,
                i,
                row["tokens"],
                row["layer"],
                arm,
                order,
                step,
                role,
                variant,
                count,
                cpu,
                cpu,
            ),
            "different order, ownership, CPU or dispatch",
        )
        wall, thread, out = args[12:]
        need(out.hex() == row["outputs"], "wrong Q4 arithmetic or destination")
        if order < 0:
            need(wall == thread == 0, "timed warmup or sanitizer")
            continue
        key = (i, arm, order, role)
        need(
            key not in result
            and 0 < wall < 120_000_000_000
            and 0 < thread <= wall + 10_000,
            "duplicate measurement or invalid clock",
        )
        result[key] = (wall, thread)
    need(len(result) == PANELS * (18 if trial else 0), "missing CPU observation")
    return result


def unseal(blob):
    stream = decompressobj()
    raw = stream.decompress(blob, (256 << 10) + 1)
    need(
        stream.eof
        and not stream.unused_data
        and not stream.unconsumed_tail
        and 0 < len(raw) <= 256 << 10,
        "bad CPU envelope",
    )
    return raw


def monitor_step(stage, packet, args, tag, output):
    monitor.validate(packet, stage["status"], stage["children"])
    need(
        stage["tag"] == tag
        and stage["argv"] == sha(encode(args))
        and stage["monitor"] == sha(packet)
        and stage["stderr"] == sha(b"")
        and stage["stdout"] == sha(output)
        and type(stage["elapsed_ns"]) is int
        and 0 < stage["elapsed_ns"] < 121_000_000_000,
        "worker binding",
    )
