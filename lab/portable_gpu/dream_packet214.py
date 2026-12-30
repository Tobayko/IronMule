"""Reconstruct logical mixed rows without calling the GGML code under test."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import dream_packet213 as plan
from . import dream_stream170 as gate
from .dream_match import need

MOD = 1 << 64
BASE = 1000003


@lru_cache(maxsize=1)
def coefficients():
    """Polynomial checksum coefficients for each expert and signed basis."""

    def numbers():
        state = plan.SEED
        while True:
            state = (1664525 * state + 1013904223) % (1 << 32)
            yield state >> 8

    stream = numbers()
    y = np.fromiter(stream, dtype=np.int32, count=8 * 2048).reshape(8, 2048) % 17 - 8
    rows = np.fromiter(stream, dtype=np.int32, count=512 * 8 * 8 * 34).reshape(
        64, 8, 8, 8, 34
    )
    x = rows[..., 2:] % 16 * (1 + rows[..., 0:1] % 15) - (1 + rows[..., 1:2] % 15)
    values = y @ x.transpose(0, 2, 1, 3, 4).reshape(512, 2048).T
    need(np.max(np.abs(values)) <= 2048 * 8 * 225, "scalar bound")
    weights = np.asarray(
        [pow(BASE, i, MOD) for i in reversed(range(512))], dtype=np.uint64
    )
    results = []
    for e in range(256):
        order = (np.arange(64) * (2 * (e // 64) + 1) + e) % 64
        result = (
            values.reshape(8, 64, 8)[:, order, :].reshape(8, 512).astype(np.uint64)
            @ weights
        )
        results.append(tuple(map(int, result)))
    return tuple(results), int(weights.sum()) * 12000001


TRIPLES = tuple(combinations(range(8), 3))


@lru_cache(maxsize=72)
def work(picks, slot):
    need(
        type(picks) is bytes
        and len(picks) in (416, 880, 2384)
        and type(slot) is int
        and slot in (0, 1),
        "shape",
    )
    rows = len(picks) // 8
    values, offset = coefficients()
    check = route = 0
    stride = pow(BASE, 512, MOD)
    for i, expert in enumerate(picks):
        logical = (i // 8 + slot * (rows // 2)) % rows
        total = offset
        for bit, k in enumerate(TRIPLES[logical // 8]):
            component = values[expert][k]
            total += -component if logical & (1 << bit) else component
        check = (check * stride + total) % MOD
    for i in sorted(range(len(picks)), key=picks.__getitem__):
        route = (route * BASE + 4096 * picks[i] + i + 1) % MOD
    groups = sum(f // 4 for f in Counter(picks).values())
    return check, route, groups


def parse(raw, stage, ranks, proof, *, direct=False):
    need(
        type(direct) is bool
        and (stage == "check" or (direct and stage in ("left", "right", "blind"))),
        "excluded transport",
    )
    need(
        type(raw) is bytes
        and 0 < len(raw) < 300000
        and raw.endswith(b"\nQ 1\n")
        and b"\r" not in raw,
        "incomplete shutdown",
    )
    it = iter(raw.decode("ascii").split("\n"))
    clock = [0, 0]
    owner = None
    last = 0
    series = []
    for case, n, slot, seq, picks in plan.cases(ranks, proof, stage):
        checksum, path, packets = work(picks, slot)
        arm_rows = []
        for trial, arm in enumerate(seq):
            line = next(it, "")
            h = list(map(int, line.split()[1:]))
            need(
                len(h) == 32
                and line == "T " + " ".join(map(str, h))
                and h[:5] == [case, n, slot, trial, ord(arm)],
                "missing or crossed trial",
            )
            need(h[5] == checksum, "different output")
            begin, end = h[6:8]
            need(last < begin < end < 2**63, "overlap")
            last = end
            ids = h[8], h[20]
            need(
                type(direct) is bool and ids[0] == (1 if direct else 2),
                "unexpected namespace leader",
            )
            if owner is None:
                owner = ids
            need(0 < ids[0] != ids[1] > 0 and ids == owner, "changed team")
            panels = 0 if arm == "A" else packets
            calls = 8 * n - (3 * panels if arm == "B" else 0)
            lanes = []
            for lane, idx in enumerate((8, 20)):
                need(
                    h[idx + 1 : idx + 6]
                    == [lane, panels, 8 * n - 4 * panels, calls, path],
                    "wrong core, path or work",
                )
                start, finish = h[idx + 6 : idx + 9], h[idx + 9 : idx + 12]
                need(clock[lane] <= start[1] < finish[1] < 2**63, "worker CPU order")
                clock[lane] = finish[1]
                lanes.append((start, finish))
            timing = gate.window(begin, end, lanes)
            need(
                timing["before"] + timing["wall"] + timing["after"] == end - begin,
                "time partition",
            )
            arm_rows.append(
                {"arm": arm, "trial": trial, "parallel": end - begin, **timing}
            )
        series.append(
            {"case": case, "slot": slot, "n": n, "packets": packets, "rows": arm_rows}
        )
    need(list(it) == ["Q 1", ""], "trailing data")
    return series
