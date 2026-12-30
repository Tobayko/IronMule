"""Sharp marginal bounds on two-request co-residence in stable J8 maps.

No assignments are recovered. Per-expert counts are sufficient for feasibility:
deal each request's runs round robin to its tokens. No run exceeds the number
of tokens and the total is exactly eight times that number.
"""

from ironmule._experience_store import encode, sha

from . import dream_reuse173 as device
from . import dream_shape121 as shape
from .dream_match import need


def classify(a, b):
    # With contiguous owners and stable ranks there is at most one seam
    # inside a tile per expert. A boundary at 8*k is between two tiles.
    shared = bool(a and b)
    return int(shared), int(shared and a % 8 != 0)


def limits(left, right, counts):
    need(type(left) is type(right) is int and min(left, right) > 0, "request sizes")
    info = shape.features(left + right, counts)
    # For each possible score use a bit set of attainable left totals.
    # Retain exact scores, since feasible left counts need not be intervals.
    target = 8 * left
    mask = (1 << (target + 1)) - 1
    out = {}
    for metric, name in enumerate(("shared", "mixed")):
        scores = [1]
        for c in counts:
            if not c:
                continue
            following = [0] * (len(scores) + 1)
            for a in range(max(0, c - right), min(c, left) + 1):
                reward = classify(a, c - a)[metric]
                for i, bits in enumerate(scores):
                    following[i + reward] |= (bits << a) & mask
            scores = following
        exact = [i for i, bits in enumerate(scores) if bits >> target]
        need(exact, "impossible split")
        out[name] = [exact[0], exact[-1]]
    return {**out, "active": info["active"], "busy": info["busy"]}


def deal(size, counts):
    need(
        type(size) is int
        and 0 < size <= 255
        and len(counts) == 256
        and all(type(c) is int and 0 <= c <= size for c in counts)
        and sum(counts) == 8 * size,
        "invalid owner counts",
    )
    rows = [[] for _ in range(size)]
    cursor = 0
    for e, c in enumerate(counts):
        for j in range(c):
            rows[(cursor + j) % size].append(e)
        cursor += c
    return rows


def witness(left, right, a, b):
    rows = deal(left, a) + deal(right, b)
    counts = [x + y for x, y in zip(a, b, strict=True)]
    table = shape.packet(left + right, counts)[1]
    result = shape.scatter(rows, table)
    shape.verify(left + right, counts, result)
    return result


def census(table, dst, left, right):
    """Call only after stable table, destination and top-eight verification."""
    seen = [0] * 256
    a = [0] * 256
    mixed = []
    busy = set()
    for jt, (e, lo, hi, _) in enumerate(table):
        if hi == lo:
            continue
        busy.add(e)
        count = sum(d < 8 * left for d in dst[lo:hi])
        seen[e] += hi - lo
        a[e] += count
        if 0 < count < hi - lo:
            mixed.append(jt)
    need(
        sum(a) == 8 * left
        and sum(seen) == 8 * (left + right)
        and all(x <= left and c - x <= right for x, c in zip(a, seen, strict=True)),
        "owner totals",
    )
    common, inside = map(
        sum,
        zip(*(classify(x, c - x) for x, c in zip(a, seen, strict=True)), strict=True),
    )
    need(inside == len(mixed), "noncontiguous request seam")
    active = sum(hi > lo for _, lo, hi, _ in table)
    result = {
        "shared": common,
        "mixed": inside,
        "shared_separate": common - inside,
        "active": active,
        "busy": len(busy),
        "extra_tiles": active - len(busy),
        "mixed_positions": sha(encode(mixed)),
    }
    if left + right == 110:
        # Q4 only. Q5 has a different mapper call and lacks a V125 witness.
        result.update(
            mixed_q4_ctas=sum(len(device.blocks("q4", j)) for j in mixed),
            repeated_logical_q4_blocks=(active - len(busy))
            * sum(k for _, _, k in device.blocks("q4", 0)),
        )
    return result


def examples():
    yield [40] * 11 + [0] * 245, [0] * 11 + [40] * 11 + [0] * 234
    yield [16] * 11 + [24] * 11 + [0] * 234, [24] * 11 + [16] * 11 + [0] * 234
    yield [20] * 22 + [0] * 234, [20] * 22 + [0] * 234
    yield [4] * 110 + [0] * 146, [0] * 110 + [4] * 110 + [0] * 36
    yield [2] * 220 + [0] * 36, [2] * 220 + [0] * 36
    yield [2] * 184 + [1] * 72, [1] * 72 + [2] * 184


def audit(cpu):
    need(sha(cpu) == shape.CPU["routed.json"], "foreign CPU study")
    import json

    evidence = []
    cache = {}
    for obj in json.loads(cpu)["records"]:
        width = obj["case"][2]
        ops = []
        for op in obj["ops"][:6]:
            counts = [c for c, num in op["widths"] for _ in range(num)]
            key = sha(encode(counts))
            if key not in cache:
                cache[key] = limits(width, width, counts)
            ops.append(dict(histogram=key, **cache[key]))
        evidence.append({"length": width, "ops": ops})
    cases = []
    for a, b in examples():
        _, table, dst, _ = witness(55, 55, a, b)
        counts = [x + y for x, y in zip(a, b, strict=True)]
        key = sha(encode(counts))
        if key not in cache:
            cache[key] = limits(55, 55, counts)
        cases.append(
            dict(
                table=sha(encode(table)),
                dst=sha(encode(dst)),
                histogram=key,
                feasible=cache[key],
                **census(table, dst, 55, 55),
            )
        )
    need(
        len({c["table"] for c in cases[:3]}) == 1
        and len({c["dst"] for c in cases[:3]}) == 3
        and cases[3]["table"] == cases[4]["table"]
        and [(c["shared"], c["mixed"]) for c in cases]
        == [(0, 0), (22, 0), (22, 22), (0, 0), (220, 220), (256, 256)],
        "counterexample failed",
    )
    return {
        "cpu_histogram_projections": evidence,
        "synthetic": cases,
        "actual_device_mixed_tiles": None,
        "per_call_110_marginal": [0, 256],
        "transfer": False,
    }
