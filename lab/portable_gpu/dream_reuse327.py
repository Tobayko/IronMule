"""Independent byte, schedule, packet assignment and clock checks for V326."""

from struct import Struct, pack

from ironmule._experience_store import encode, sha

from . import dream_packed309 as old
from .dream_match import need

PLAN = "aad6bc57f8eceffe91d5788d282c115313ff3ee06c132ad019f4f6eb5ea8176e"
IMAGES = {
    "check": "e5e46a5669daa67c13199da2812d1b507b9364eab7aa58301546a36ffde28281",
    "native": "c06ce0eeba62d0150d4221254dfec75a434fc87afdc1de74013d979ccb771f3b",
}
REFERENCE = "271bfb95ea802922ad67cd1cf8a9a90e3653db08b4960f8d32a96619b9939596"
ROW = Struct("<20i4Q32s")
CPU = 2
PARTS = range(4)
ROUNDS = range(1, 9)


def schedule(trial, part):
    need(
        type(trial) is int
        and trial in range(9)
        and type(part) is int
        and part in PARTS,
        "unexpected round",
    )
    for pos in range(32):
        i = part + 4 * ((5 * pos + 13 * trial) % 32)
        for warm in range(3):
            yield i, warm, -1, -1, -1, warm, 0
        if not trial:
            continue
        shift = ((trial - 1) ^ i) % 8
        arms = (1, 2) if shift % 4 < 2 else (2, 1)
        for arm in arms:
            for order in (0, 1) if shift < 4 else (1, 0):
                for step, label in enumerate(old.check.ORDERS[order]):
                    role = old.check.ORDERS[0].index(label)
                    yield (
                        i,
                        arm,
                        order,
                        step,
                        role,
                        arm if label == "B" else 0,
                        shift % 2,
                    )


def counters(row, variant, base):
    """Predict visits from frequencies without using the candidate's group planner."""
    need(variant in (0, 1, 2) and base in (0, 1), "unknown intervention")
    widths = [0] * 4
    banks = [0, 0]
    changes = unique = 0
    start = 1 - base if variant == 2 else base
    for n, experts in row["frequency"]:
        count = (n + 2) // 3
        pairs = 0 if n == 1 else 3 * count - n
        widths[1] += experts * (n == 1)
        widths[2] += experts * pairs
        widths[3] += experts * (count - pairs - (n == 1))
        second = count // 2 if variant == 1 else 0
        banks[start] += experts * (count - second)
        banks[1 - start] += experts * second
        changes += experts * (count - 1) if variant == 1 else 0
        unique += experts * (1 + (second > 0))
    need(
        sum(widths) == sum(banks)
        and sum(k * v for k, v in enumerate(widths)) == row["slots"],
        "incomplete work",
    )
    return (*widths, *banks, changes, unique)


def parse(payload, book, golden, trial, part):
    expected = tuple(schedule(trial, part))
    n = 32 * (15 if trial else 3)
    weights = b"".join(
        bytes.fromhex(r[k])
        for r in book["weights"]
        for k in ("raw", "packed", "packed")
    )
    need(
        sha(encode(book) + b"\n") == old.gen.BOOK
        and sha(encode(golden) + b"\n") == REFERENCE
        and type(payload) is bytes
        and len(expected) == n
        and len(payload) == 24 + 576 + 32 * old.META.size + n * ROW.size + 12
        and payload[:24] == b"IM326v1\n" + pack("<4i", trial, part, int(not trial), CPU)
        and payload[24:600] == weights
        and payload[-12:] == pack("<3i", n, 326, CPU),
        "unknown inputs, replica, length, CPU or round",
    )
    cursor = 600
    for i in range(part, 128, 4):
        row = book["inputs"][i]
        fields = old.META.unpack_from(payload, cursor)
        cursor += old.META.size
        count = sum(counters(row, 0, 0)[:4])
        need(
            fields[:5] == (i, row["projection"], row["tokens"], count, CPU)
            and [v.hex() for v in fields[5:]]
            == [
                row["ids"],
                row["fp32"],
                row["quantized"],
                row["sample"],
                golden[str(i)],
            ],
            "routing, activations, scalar or library reference",
        )
    result = {}
    for serial, (i, arm, order, step, role, variant, base) in enumerate(expected):
        row = book["inputs"][i]
        fields = ROW.unpack_from(payload, cursor)
        cursor += ROW.size
        need(
            fields[:12]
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
                base,
                CPU,
                CPU,
            )
            and fields[12:20] == counters(row, variant, base),
            "dispatch or address counter",
        )
        wall, thread, sweep, busy, out = fields[20:]
        need(out.hex() == golden[str(i)], "output drift")
        for a, b in ((wall, thread), (sweep, busy)):
            old.check.clocks(trial if order >= 0 else 0, a, b)
        if order >= 0:
            key = i, arm, order, role
            need(key not in result, "duplicate call")
            result[key] = (wall, thread, sweep, busy)
    need(
        cursor == len(payload) - 12 and len(result) == (384 if trial else 0),
        "incomplete comparisons",
    )
    return result


def validate(plan, book, golden, image, record, packet, blob, trial, part):
    kind = "native" if trial else "check"
    need(
        sha(encode(plan) + b"\n") == image["plan"] == PLAN
        and sha(encode(image) + b"\n") == IMAGES[kind],
        "wrong binary",
    )
    raw = old.check.unseal(blob)
    tag = f"q327r{trial}s{part}"
    command = plan["commands"][kind][-1] + [str(trial), str(part)]
    old.check.monitor(record["stage"], packet, command, tag, raw)
    contract = {
        "trial": trial,
        "part": part,
        "binary": image["binary"],
        "plan": PLAN,
        "schedule": sha(encode(list(schedule(trial, part)))),
        "stage": record["stage"],
    }
    need(encode(record) == encode(contract), "unbound invocation")
    times = parse(raw, book, golden, trial, part)
    need(
        sum(w + s for w, _, s, _ in times.values()) < record["stage"]["elapsed_ns"],
        "overlapping intervals",
    )
    return times
