"""Audit destination identity, orders, padding and both original references."""

from collections import Counter
from hashlib import sha256
from struct import pack, unpack

import numpy as np

from ironmule._experience_store import sha

from . import dream_quant226 as plan
from . import dream_quant227 as oracle
from .dream_match import need


def route(ids):
    """Stable independent reconstruction by sorting physical destination numbers."""
    need(
        type(ids) is bytes
        and 0 < len(ids) < 4096
        and len(ids) % 8 == 0
        and all(len(set(ids[k : k + 8])) == 8 for k in range(0, len(ids), 8)),
        "duplicate or partial ranks",
    )
    lengths = Counter(ids)
    counts = [0] * 4
    stream = []
    targets = [0] * len(ids)
    visits = Counter()
    for k in sorted(range(len(ids)), key=ids.__getitem__):
        expert = ids[k]
        seen = visits[expert]
        size = min(4, lengths[expert] - 4 * (seen // 4))
        if seen % 4 == 0:
            counts[size - 1] += 1
        visits[expert] += 1
        stream.append((size - 1) * 4096 + k)
        targets[k] = size
    need(
        sum((i + 1) * n for i, n in enumerate(counts)) == len(ids),
        "incomplete dispatch",
    )
    return pack(f"<{len(ids)}H", *stream), counts, bytes(targets)


def placement(n, slot, ids):
    need(
        n in plan.LENGTHS and slot in (0, 1) and len(ids) == 8 * n,
        "different placement",
    )
    start = sum(plan.LENGTHS[: plan.LENGTHS.index(n)])
    logical = (np.arange(n) + slot * (n // 2)) % n
    rows = start + logical.repeat(8)
    base = np.frombuffer(ids, dtype=np.uint8).astype(np.int32) * 73
    cols = (base[:, None] + np.arange(512, dtype=np.int32)) % 512
    return rows, cols


def verify_case(cursor, case, order, basis):
    code, n, slot, ids = case
    expected, counts, target = route(ids)
    args = unpack("<8I", cursor(32))
    need(
        args[:6] == (code, n, slot, order, sum(counts), n * 8 * 512),
        "missing order or calls",
    )
    need(cursor(len(expected)) == expected, "incorrect scatter")
    a, b, aa = (cursor(32) for _ in range(3))
    rows, cols = placement(n, slot, ids)
    words = basis[rows[:, None], cols]
    digest = sha256(words.tobytes()).digest()
    need(a == digest == aa and args[7] == 0, "reference or placement disagreement")
    need(
        (b == digest) == (args[6] == 0) and args[6] <= args[5],
        "inconsistent error counter",
    )
    # Return to logical client order, separately from reconstruction of the physical bytes.
    shift = slot * 4 * n
    logical = np.roll(words, shift, axis=0)
    return {
        "case": code,
        "rows": n,
        "slot": slot,
        "order": order,
        "panels": counts,
        "compared": args[5],
        "errors": args[6],
        "expected": digest.hex(),
        "observed": b.hex(),
        "logical": sha(logical.tobytes()),
    }, target[shift:] + target[:shift]


def audit(raw, image, ranks, proof):
    need(
        type(raw) is bytes
        and len(raw) == plan.EXTENT
        and raw[:8] == b"IM226v1\0"
        and raw[-8:] == b"DONE226\0",
        "damaged envelope",
    )
    offset = 8

    def take(size):
        nonlocal offset
        start = offset
        offset += size
        need(offset <= len(raw) - 8, "incomplete record")
        return raw[start:offset]

    w = oracle.decode_weights(take(plan.WEIGHT_BYTES))
    oracle.verify_banks(w, take(256 * 32))
    inputs = plan.stimuli(image)
    y = oracle.decode_activations(
        take(plan.INPUT_BYTES), inputs[plan.CHANNELS * plan.WIDTH :]
    )
    zero, stale, single, multi = unpack("<4I", take(16))
    need(
        zero == y[2] == len(range(0, plan.ROWS, 9))
        and stale <= 16 * zero
        and single <= 512 * zero
        and multi <= 256 * zero,
        "unexpected zero-block intervention",
    )
    values = oracle.basis(w, y)
    need(
        len({row.tobytes() for row in values}) == plan.ROWS, "indistinguishable tokens"
    )
    records = []
    layouts = {}
    for case in plan.picks(ranks, proof):
        for order in (0, 1):
            row, sizes = verify_case(take, case, order, values)
            records.append(row)
            key = case[0] // 2
            shape = layouts.setdefault(key, {})
            pair = (row["logical"], sizes)
            need(shape.setdefault(case[2], pair) == pair, "order mismatch")
    need(
        offset == len(raw) - 8 and len(records) == 36 and len(layouts) == 9,
        "incomplete coverage",
    )
    switches = []
    for key in sorted(layouts):
        lhs, rhs = layouts[key][0], layouts[key][1]
        need(lhs[0] == rhs[0], "logical disagreement")
        switches.append(
            sum((a == 4) != (b == 4) for a, b in zip(lhs[1], rhs[1], strict=True))
        )

    def summary(n):
        group = [t for t in records if t["rows"] == n]
        return {
            "cases": len(group),
            "positions": sum(t["compared"] for t in group),
            "differences": sum(t["errors"] for t in group),
            "panels": [sum(t["panels"][i] for t in group) for i in range(4)],
        }

    return {
        "series": records,
        "summary": {str(n): summary(n) for n in plan.LENGTHS},
        "basis": sha(values.tobytes()),
        "shape": list(values.shape),
        "physical_to_logical_changes": switches,
        "positions": sum(t["compared"] for t in records),
        "differences": sum(t["errors"] for t in records),
        "zero_blocks": {
            "blocks": zero,
            "stale_sums": stale,
            "gemv_changed": single,
            "panel_changed": multi,
        },
        "model_inputs": False,
        "service_labels": 0,
        "device_run": False,
        "qualifies": False,
    }
