"""Fixed follow-up with 12 independently generated challenges and five ablations."""

import hashlib
from struct import pack

from ironmule._experience_store import encode, sha

from . import dream_bit267 as emit
from . import dream_tiles265 as first
from .dream_match import need

plan = emit.old.panels
COUNT = emit.PANELS
ROUNDS = emit.ROUNDS
monitor_step = first.monitor_step
unseal = first.unseal
OLD_BOOK = "442de34f462606c7dd25dcfbed4c3b1439080434d9af22f1ee3a93392a4f3f5c"


def extra(seed):
    need(type(seed) is bytes and len(seed) == 32, "invalid challenge seed")
    seen = set(plan.LENGTHS) | {110, 52}
    for index in range(12):
        data = hashlib.shake_256(seed + bytes([index])).digest(128)
        regime = index % 3
        low, high = ((8, 75), (76, 190), (120, 255))[regime]
        n = next(
            low + d % (high - low + 1)
            for d in data
            if low + d % (high - low + 1) not in seen
        )
        seen.add(n)
        shift = 1 + int.from_bytes(data[:2], "little") % (n - 1)

        def experts(i, regime=regime, data=data, shift=shift):
            if regime == 0:
                base = 8 * i
            elif regime == 1:
                base = 7 * i if i < shift else data[3] + i // 9
            else:
                base = (i % 13) * 11 if i % 29 < 7 else data[4] + 31 * (i // 23)
            return bytes((data[5] + base + (data[6] | 1) * j) & 255 for j in range(8))

        yield f"blind-{regime}-{n}", data[7] % 3, b"".join(experts(i) for i in range(n))


def unseen():
    seed = bytes.fromhex(sha(emit.generate()))
    for i, (tag, layer, ids) in enumerate(extra(seed)):
        _, _, info = plan.rules.oracle(ids)
        n = len(ids) // 8
        y = plan.activation(tag, n)
        packed = y[2].tobytes()
        row = {
            "tag": tag,
            "set": "new",
            "layer": layer,
            "tokens": n,
            "ids": sha(ids),
            "tiles": info["active"],
            "pairs": info["pairs"],
            "ds4": sha(packed),
            "crosscheck": (11 + i * 23) % len(ids),
        }
        yield row, y, ids, pack("<3i", plan.COUNT + i, layer, n) + ids + packed


def extend(book, payload):
    need(
        sha(encode(book) + b"\n") == OLD_BOOK and sha(payload) == book["vectors"],
        "changed first panel",
    )
    banks = payload[16 : 16 + plan.LAYERS * 256 * 2 * plan.SLICE]
    need(sha(banks) == book["banks"], "different experts")
    decoded = plan.decode(banks)
    output = bytearray(pack("<4i", 267, COUNT, plan.WIDTH, plan.LAYERS) + payload[16:])
    rows = list(book["panels"])
    for row, y, ids, packet in unseen():
        bank = tuple(v[row["layer"]] for v in decoded)
        result = plan.reference(bank, y, ids)
        pos = row["crosscheck"]
        control = plan.oracle.project(
            tuple(v[ids[pos]] for v in bank),
            tuple(v[pos // 8 : pos // 8 + 1] for v in y),
        )
        need(
            control[0, :, 0].tobytes() == result[pos].tobytes(), "wrong blind reference"
        )
        rows.append({**row, "outputs": sha(result.tobytes())})
        output += packet
    linked = {
        **book,
        "study": 267,
        "parent": OLD_BOOK,
        "panels": rows,
        "vectors": sha(output),
        "bytes": len(output),
    }
    validate(linked, book)
    return bytes(output), linked


def validate(book, original):
    need(
        sha(encode(original) + b"\n") == OLD_BOOK and len(book["panels"]) == COUNT,
        "foreign schedule",
    )
    rows = list(original["panels"])
    size = original["bytes"]
    for row, _, _, packet in unseen():
        h = book["panels"][len(rows)]["outputs"]
        need(type(h) is str and plan.DIGEST.fullmatch(h), "missing output")
        rows.append({**row, "outputs": h})
        size += len(packet)
    linked = {
        **original,
        "study": 267,
        "parent": OLD_BOOK,
        "panels": rows,
        "vectors": book["vectors"],
        "bytes": size,
    }
    need(
        plan.DIGEST.fullmatch(linked["vectors"])
        and len({r["ids"] for r in rows}) == COUNT
        and encode(linked) == encode(book),
        "altered new panels",
    )


def schedule(trial):
    need(type(trial) is int and trial in (0, *ROUNDS), "unexpected trial")
    for pos in range(COUNT):
        panel = (13 * trial + (1, 1, 5, 7, 11, 13)[trial] * pos) % COUNT
        for arm in range(6):
            yield panel, arm, -1, -1, -1, arm
        if trial:
            arms = (1, 2, 3, 4, 5)
            start = (trial + pos) % 5
            for arm in arms[start:] + arms[:start]:
                left, right = emit.ARMS[arm - 1]
                for order in ((trial + pos) % 2, (trial + pos + 1) % 2):
                    for step, label in enumerate(first.ORDERS[order].split()):
                        role = ("A", "B", "AA").index(label)
                        yield (
                            panel,
                            arm,
                            order,
                            step,
                            role,
                            right if role == 1 else left,
                        )


def parse(payload, book, trial, cpu):
    contract = list(schedule(trial))
    n = COUNT * (36 if trial else 6)
    need(
        type(payload) is bytes
        and type(cpu) is int
        and 0 <= cpu < 4096
        and len(book["panels"]) == COUNT
        and len(contract) == n
        and len(payload) == 24 + first.ROW.size * n
        and payload[:16] == b"IMT268.\n" + pack("<ii", trial, int(not trial))
        and payload[-8:] == pack("<ii", n, 268),
        "incomplete CPU recording",
    )
    result = {}
    for call, (i, arm, order, step, role, variant) in enumerate(contract):
        row = book["panels"][i]
        args = first.ROW.unpack_from(payload, 16 + call * first.ROW.size)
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
    need(len(result) == COUNT * (30 if trial else 0), "missing CPU observation")
    return result
