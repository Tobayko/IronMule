"""Generate physically consistent diagnostic maps and compact broadcast Q8_1 inputs.

CPU-only format tests for the one-channel, eight-choice subset. Integer tags
stand in for weights. No inference, candidate code or latency estimates.
"""

import itertools

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_shape121 as geometry
from .dream_match import need

BLOCK = np.dtype([("ds", "<f2", (4, 2)), ("qs", "i1", (4, 32))])


def archived(n, case):
    """Does the old test permutation resemble the stable native mapping?"""
    need(type(case) is int and 0 <= case < 3, "synthetic case")
    counts = geometry.patterns(n)[case]
    order = [(37 * i + 97 * case) % (8 * n) for i in range(8 * n)]
    need(len(set(order)) == 8 * n, "not a permutation")
    start = duplicate = descending = 0
    for count in counts:
        tokens = [d // 8 for d in order[start : start + count]]
        duplicate += count - len(set(tokens))
        descending += sum(u > v for u, v in itertools.pairwise(tokens))
        start += count
    return {
        "n": n,
        "case": case,
        "duplicates": duplicate,
        "inversions": descending,
        "distinct": not duplicate,
        "stable": not (duplicate or descending),
    }


def original(n):
    """Synthetic exact multiples of 1/256. Each 32-value group peaks at 127."""
    need(type(n) is int and 0 < n <= 256, "rows")
    idx = np.arange(n * 2048, dtype=np.uint32)
    y = (geometry.panel.short_oracle.oracle._mix(idx) % 63).astype(np.int16) - 31
    y = y.reshape(n, 16, 4, 32)
    y[:, :, :, 0] = 127
    return y.astype("i1")


def compact(data):
    """Materialize 16 planes, each with a 144-byte block per compact slot."""
    tokens, _, dest, _ = data
    n = len(tokens)
    source = original(n)
    picked = source[np.asarray(dest) // 8]
    blocks = np.empty((8 * n, 16), dtype=BLOCK)
    blocks["qs"] = picked
    blocks["ds"][..., 0] = 1 / 256
    blocks["ds"][..., 1] = picked.sum(axis=-1) / 256
    return blocks.T.tobytes()


def validate(n, counts, data, raw):
    geometry.verify(n, counts, data)
    need(type(raw) is bytes and len(raw) == 8 * n * 16 * 144, "bad broadcast extent")
    fields = np.frombuffer(raw, "u1").reshape(16, 8 * n, 144)
    # Independent inverse gather into token order. No lookup by dest here.
    meta = fields[:, :, :16].copy().view("<f2").reshape(16, 8 * n, 4, 2)
    y = fields[:, :, 16:].view("i1").reshape(16, 8 * n, 4, 32)
    need(
        np.all(meta[..., 0] == 1 / 256)
        and np.array_equal(meta[..., 1].astype(np.float32) * 256, y.sum(axis=-1)),
        "DS4 mismatch",
    )
    in_order = y[:, data[3]].transpose(1, 0, 2, 3).reshape(n, 8, 16, 4, 32)
    ref = original(n)
    need(
        np.array_equal(in_order, np.broadcast_to(ref[:, None], in_order.shape)),
        "not a token broadcast",
    )
    return y


def project(n, counts, data, logical):
    """Compare two integer projections for every destination and every K block."""
    need(sorted(logical) == list(range(256)), "weight permutation")
    raw = compact(data)
    y = validate(n, counts, data, raw)
    # Direct token-major reference, before rearranging for the expert kernel.
    coeff = np.arange(1, 129, dtype=np.int32)
    source = original(n).reshape(n, 16, 128).astype(np.int32)
    labels = np.array(logical, dtype=np.int32)[np.array(data[0]).reshape(-1)]
    reference = (source @ coeff).repeat(8, axis=0) + (labels[:, None] + 1) * source.sum(
        axis=2, dtype=np.int32
    ).repeat(8, axis=0)
    # Actual tile traversal. Recover destinations by compact index.
    result = np.empty_like(reference)
    seen = np.zeros(8 * n, dtype=np.int32)
    for expert, start, end, _ in data[1]:
        if end == start:
            continue
        target = data[2][start:end]
        values = y[:, start:end].reshape(16, end - start, 128)
        result[target] = (values @ (coeff + logical[expert] + 1)).T
        seen[target] += 1
    need(
        np.all(seen == 1) and np.array_equal(result, reference), "wrong scattered tags"
    )
    return {
        "input": sha(raw),
        "tags": sha(result.astype("<i4").tobytes()),
        "outputs": result.size,
        "blocks": len(raw) // 144,
    }


def challenge(n, counts):
    sorted_counts = sorted(counts, reverse=True)
    identity = list(range(256))
    control = geometry.packet(n, sorted_counts)
    moved, permuted = geometry.permute(n, sorted_counts)
    inverse = [0] * 256
    for e in identity:
        inverse[(37 * e + 83) % 256] = e
    results = {
        "canonical": project(n, sorted_counts, control, identity),
        "permuted": project(n, moved, permuted, inverse),
    }
    need(results["canonical"]["tags"] == results["permuted"]["tags"], "label drift")
    busy = sum(c > 0 for c in counts)
    for key, count in zip(
        ("minimum", "maximum"), geometry.bounds(n, busy), strict=True
    ):
        c = geometry.construct(n, busy, count)
        results[key] = project(n, c, geometry.packet(n, c), identity)
    return results


def audit(cpu):
    need({k: sha(v) for k, v in cpu.items()} == geometry.CPU, "unbound histograms")
    document = geometry.history.source.PARSE(cpu["routed.json"])
    checked = {}
    for row in document["records"]:
        n = row["case"][2] * 2
        for op in row["ops"][:6]:
            counts = list(geometry.history.check.widths(op["widths"], n).elements())
            digest = sha(encode(sorted(counts)))
            if digest not in checked:
                checked[digest] = {"width": n, "cases": challenge(n, counts)}
    rows = [archived(n, c) for n in geometry.ROWS for c in range(3)]
    return dict(
        legacy=rows,
        distinct=sum(r["distinct"] for r in rows),
        ordered=sum(r["stable"] for r in rows),
        synthetic=checked,
        kind="isolated_cpu_input_validation",
        service_transfer=None,
        actual_gpu_routes=False,
        qualified=False,
        next="pause",
        **geometry.history.p.plan.DENY,
    )
