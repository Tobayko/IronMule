"""Independent integer oracle, work and clock checks for the fixed GEMV experiment."""

from functools import lru_cache

import numpy as np

from . import dream_ggml162 as trace
from . import dream_stream169 as test
from .dream_match import need

MOD = 1 << 64
MUL = 1000003


@lru_cache(maxsize=16)
def reference(seed):
    """Regenerate logical tensors directly, with no native packing or SIMD.

    A row receipt is a rolling integer checksum. The native program separately
    checks every byte, and the outer archive binds the entire raw transcript.
    """
    need(
        seed in {s for cases in test.CASES.values() for s, _, _ in cases},
        "unknown seed",
    )

    def numbers():
        state = seed
        while True:
            state = (1664525 * state + 1013904223) % (1 << 32)
            yield state >> 8

    stream = numbers()
    y = np.fromiter(stream, dtype=np.int32, count=8 * 2048).reshape(8, 2048) % 31 - 15
    raw = np.fromiter(stream, dtype=np.int32, count=512 * 8 * 8 * 34).reshape(
        64, 8, 8, 8, 34
    )
    # Native loops traverse group, K-block, channel, sub-block, index.
    x = raw[..., 2:] % 16 * (1 + raw[..., 0:1] % 15) - (1 + raw[..., 1:2] % 15)
    values = y @ x.transpose(0, 2, 1, 3, 4).reshape(512, 2048).T
    need(np.max(np.abs(values)) < 8000000, "integer bound")
    p = np.asarray([pow(MUL, i, MOD) for i in reversed(range(512))], dtype=np.uint64)
    words = (values + 8000001).reshape(8, 64, 8).astype(np.uint64)
    return words, p


@lru_cache(maxsize=64)
def identity(seed, n, distinct, mode):
    need(
        (seed, n, distinct) in [c for cases in test.CASES.values() for c in cases]
        and mode in (("A", "B") if distinct else ("A", "B", "H", "D")),
        "unregistered data",
    )
    words, p = reference(seed)
    count = 2 * n
    # Visit-major for the cyclic arms, expert-major for grouped.
    jobs = [(i, j) for j in range(4) for i in range(count)]
    if mode == "B":
        jobs.sort()
    mult = pow(MUL, 512, MOD)
    order = checksum = 0
    cache = {}
    for pos, (copy, visit) in enumerate(jobs):
        expert = (
            seed % count if mode == "H" else (copy + seed + n * (mode == "D")) % count
        )
        slot = (expert + visit) % 8 if distinct else pos % 8
        order = (order * MUL + 8 * expert + slot + 1) % MOD
        key = (expert if distinct else 0, slot)
        if key not in cache:
            row = words[slot]
            if distinct:
                step = 2 * (expert // 64) + 1
                row = row[(np.arange(64) * step + expert) % 64]
            cache[key] = int(row.reshape(-1) @ p)
        checksum = (checksum * mult + cache[key]) % MOD
    return order, checksum


def window(begin, end, lanes):
    """Wall and thread time stay distinct, even if the last finisher changes."""
    need(len(lanes) == 2, "worker count")
    start = min(s[2] for s, t in lanes)
    stop = max(t[0] for s, t in lanes)
    total = stop - start
    workers = []
    for a, b in lanes:
        need(begin <= a[0] <= a[2] < b[0] <= b[2] <= end, "escaped worker interval")
        valid = trace.clock_valid([a, b])
        width = b[0] - a[2]
        c = b[1] - a[1]
        lower = max(0, c - (a[2] - a[0]) - (b[2] - b[0]))
        upper = min(width, c)
        workers.append(
            {
                "wall": width,
                "offset": a[2] - start,
                "charge": [lower, upper] if valid else None,
            }
        )
    result = {
        "wall": total,
        "workers": workers,
        "before": start - begin,
        "after": end - stop,
        "aligned": None,
        "observed": None,
        "unexplained": None,
    }
    if all(w["charge"] is not None for w in workers):
        q, p = (
            [
                max(w["charge"][k] + offset * w["offset"] for w in workers)
                for k in (0, 1)
            ]
            for offset in (0, 1)
        )
        need(
            0 <= q[0] <= q[1] <= total and 0 <= p[0] <= p[1] <= total,
            "bad worker bounds",
        )
        result.update(aligned=q, observed=p, unexplained=[total - p[1], total - p[0]])
    return result


def parse(raw, stage):
    need(
        type(raw) is bytes
        and 0 < len(raw) < 200000
        and raw.endswith(b"\nQ 1\n")
        and b"\r" not in raw,
        "incomplete shutdown",
    )
    it = iter(raw.decode("ascii").split("\n"))
    result = []
    owner = None
    last = 0
    cpu = [0, 0]
    for seed, n, d, seq in test.plan(stage):
        for trial, arm in enumerate(seq):
            s = next(it, "")
            need(s.startswith("G ") and len(s) < 1024, "wrong packet")
            h = list(map(int, s.split()[1:]))
            need(
                len(h) == 28
                and s == "G " + " ".join(map(str, h))
                and h[:5] == [seed, n, d, trial, ord(arm)],
                "missing or crossed trial",
            )
            need(tuple(h[5:7]) == identity(seed, n, d, arm), "changed work or output")
            prep, begin, end = h[7:10]
            need(last < prep < begin < end, "overlap")
            last = end
            tids = h[10], h[19]
            if owner is None:
                owner = tids
            need(0 < tids[0] != tids[1] > 0 and owner == tids, "changed team")
            lanes = []
            for lane, idx in enumerate((10, 19)):
                need(
                    h[idx + 1 : idx + 3] == [lane, 8 * n] and h[idx + 4] >= cpu[lane],
                    "wrong lane, count or CPU clock",
                )
                lanes.append((h[idx + 3 : idx + 6], h[idx + 6 : idx + 9]))
                cpu[lane] = h[idx + 7]
            timing = window(begin, end, lanes)
            result.append(
                {
                    "seed": seed,
                    "n": n,
                    "distinct": d,
                    "trial": trial,
                    "arm": arm,
                    "prepare": begin - prep,
                    "parallel": end - begin,
                    **timing,
                }
            )
    need(list(it) == ["Q 1", ""], "trailing data")
    return result
