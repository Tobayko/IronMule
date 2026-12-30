"""Read-only validation of the CPU diagnostic. No adoption or service decision."""

from struct import Struct, pack
from zlib import decompressobj

from ironmule._experience_store import encode, sha

from . import dream_vertical299 as design
from .dream_match import need

PLAN = "ced9581d092b2dc41b3da5e0c923eb06f1cf627b9891ff5478c6a3cd6753b37d"
data = design.data
ROW = data.old.first.ROW
PACKING = Struct("<4i6Q32s")
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
CPU = 2


def unseal(blob):
    limit = 24 + PACKING.size + ROW.size * data.COUNT * 57
    need(type(blob) is bytes and 0 < len(blob) <= limit + 1024, "overlong recording")
    reader = decompressobj()
    raw = reader.decompress(blob, limit + 1)
    need(
        reader.eof
        and not reader.unused_data
        and not reader.unconsumed_tail
        and len(raw) <= limit,
        "bad record envelope",
    )
    return raw


def schedule(trial):
    need(type(trial) is int and trial in (0, *design.ROUNDS), "trial id")
    factor = (1, 1, 5, 7, 11, 13, 17, 19, 23, 25)[trial]
    for pos in range(data.COUNT):
        panel = (pos * factor + trial * 13) % data.COUNT
        for arm in range(9):
            yield panel, arm, -1, -1, -1, arm
        if not trial:
            continue
        arms = tuple(range(1, 9))
        start = (trial + pos) % len(arms)
        for arm in arms[start:] + arms[:start]:
            first = (trial + pos) % 2
            for order in (first, 1 - first):
                for step, label in enumerate(ORDERS[order]):
                    role = ORDERS[0].index(label)
                    yield panel, arm, order, step, role, arm if label == "B" else 0


def clocks(trial, wall, cpu):
    if trial:
        need(0 < wall <= 120_000_000_000 and 0 < cpu <= wall + 10_000, "clock error")
    else:
        need(wall == cpu == 0, "timed check")


def parse(payload, book, trial, cpu):
    n = data.COUNT * (57 if trial else 9)
    contract = tuple(schedule(trial))
    need(
        sha(encode(book) + b"\n") == design.MANIFEST
        and type(cpu) is int
        and cpu == CPU
        and type(payload) is bytes
        and len(contract) == n
        and len(payload) == 24 + PACKING.size + n * ROW.size
        and payload[:16] == b"IMT299.\n" + pack("<2i", trial, int(not trial))
        and payload[-8:] == pack("<2i", n, 299),
        "wrong input, length, CPU, round or footer",
    )
    p = PACKING.unpack_from(payload, 16)
    need(
        p[:4] == (cpu, cpu, data.WEIGHTS, data.WEIGHTS)
        and p[-1].hex() == book["packed"],
        "packing evidence",
    )
    costs = {}
    for j, key in enumerate(("allocate", "transpose", "verify")):
        costs[key] = p[4 + j * 2 : 6 + j * 2]
        clocks(trial, *costs[key])
    run = {}
    for serial, (i, arm, order, step, role, variant) in enumerate(contract):
        row = book["panels"][i]
        args = ROW.unpack_from(payload, 16 + PACKING.size + serial * ROW.size)
        need(
            args[:12]
            == (
                serial,
                i,
                row["tokens"],
                row["layer"],
                arm,
                order,
                step,
                role,
                variant,
                row["tiles"],
                cpu,
                cpu,
            ),
            "mislabeled call, order, dispatch, CPU or ownership",
        )
        wall, thread, out = args[12:]
        need(out.hex() == row["outputs"], "incorrect arithmetic or scatter")
        clocks(trial if order >= 0 else 0, wall, thread)
        if order >= 0:
            key = i, arm, order, role
            need(key not in run, "duplicate call")
            run[key] = (wall, thread)
    need(len(run) == (data.COUNT * 48 if trial else 0), "missing experiment")
    return run, costs


def monitor(phase, packet, command, tag, output):
    data.old.monitor_step(phase, packet, command, tag, output)
    need(
        set(phase)
        == {
            "tag",
            "argv",
            "elapsed_ns",
            "monitor",
            "status",
            "children",
            "stdout",
            "stderr",
        },
        "additional execution fields",
    )


def check_run(record, packet, blob, trial, plan, book, image):
    need(sha(encode(plan) + b"\n") == PLAN and image["plan"] == PLAN, "wrong study")
    raw = unseal(blob)
    tag = f"run300r{trial}"
    kind = "native" if trial else "check"
    monitor(
        record["stage"], packet, plan["commands"][kind][-1] + [str(trial)], tag, raw
    )
    expected = {
        "binary": image["binary"],
        "book": design.MANIFEST,
        "schedule": sha(encode(list(schedule(trial)))),
        "trial": trial,
        "stage": record["stage"],
    }
    need(encode(record) == encode(expected), "worker substitution")
    run, cost = parse(raw, book, trial, plan["machine"]["cpu"])
    elapsed = sum(w for w, _ in run.values()) + sum(w for w, _ in cost.values())
    need(elapsed < record["stage"]["elapsed_ns"], "impossible time budget")
    return run, cost
