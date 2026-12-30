"""Independently replay hybrid cache metadata for the exact cold V142 schedule.

One compact receipt per applied segment. No model weights or inferred times.
The recurrent source map carries state between different physical slots.
The K/V row calculation below is specific to a cold stream without eviction.
"""

import struct
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_host142 as host
from .dream_match import need

STRIDE = 1024
WIDTH = 16


class Reader:
    def __init__(self, data):
        need(
            type(data) is bytes and 0 < len(data) <= 1 << 20 and len(data) % 2 == 0,
            "bad metadata buffer",
        )
        self.raw = data
        self.offset = 0

    def take(self, n=1):
        need(
            type(n) is int and 0 < n <= 1024 and self.offset + 2 * n <= len(self.raw),
            "truncated metadata",
        )
        vals = struct.unpack_from(f"<{n}H", self.raw, self.offset)
        self.offset += 2 * n
        return vals

    def expect(self, value):
        need(self.take()[0] == value, "unexpected witness boundary")


def transition(reader, submit, previous):
    """Check K/V independently of recurrent ownership, then follow each live tag."""
    n, width, pad, head, span, zero = reader.take(6)
    ids = list(dict.fromkeys(s for s, _, _ in submit))
    need(
        n == len(submit)
        and 1 <= n <= 512
        and width == len(ids)
        and 0 < width <= WIDTH
        and head + span <= WIDTH
        and span == width,
        "unexplained recurrent extent",
    )
    need(
        ids == list(range(ids[0], ids[0] + width)) and ids[-1] < WIDTH,
        "nonrectangular IDs",
    )
    need(
        n % width == 0
        and [s for s, _, _ in submit] == [s for s in ids for _ in range(n // width)],
        "unexpected order",
    )
    for s, p, _ in submit:
        key, value = reader.take(2)
        need(key == value == s * STRIDE + p, "unexpected cold K/V placement")
    length = max(p for _, p, _ in submit) + 1
    need(pad == 256 * ((length + 255) // 256), "wrong attention extent")
    sources = reader.take(span)
    tails = tuple(v - 1 for v in reader.take(WIDTH))
    assigned = [v for v in tails if v >= 0]
    need(
        bool(assigned)
        and len(assigned) == len(set(assigned))
        and max(assigned) < WIDTH,
        "ambiguous tail",
    )
    prompt = submit[0][1] == 0
    moved = 0
    for s, t in enumerate(tails):
        old = previous[s]
        if s not in ids:
            need(t == old, "unrelated sequence changed")
            continue
        j = ids.index(s)
        need(t == head + j and (old < 0) == prompt, "wrong state destination or age")
        if prompt:
            need(
                zero == head + 1 and sources[j] == head and sources[j] not in previous,
                "new sequence reads an existing state",
            )
        else:
            need(zero == 0 and sources[j] == old, "wrong recurrent source")
            moved += int(t != old)
    return tails, {
        "width": width,
        "rows": n,
        "pad": pad,
        "prompt": prompt,
        "moves": moved,
        "distinct_tail_ids": sum(tails[s] != s for s in ids),
    }


def panel(reader, calls):
    last = {s: i for i, call in enumerate(calls) for s, _, _ in call}
    tails = (-1,) * WIDTH
    counts = Counter(
        calls=len(calls),
        rows=0,
        segments=0,
        moved=0,
        different=0,
        first_decode_moves=0,
        pairs55=0,
        pairs55_different=0,
        wide=0,
    )
    first = True
    for i, call in enumerate(calls):
        active = list(dict.fromkeys(s for s, _, _ in call))
        widths = host.check.decode.groups(active)
        cursor = 0
        for width in widths:
            size = width * len(call) // len(active)
            tails, obs = transition(reader, call[cursor : cursor + size], tails)
            need(obs["width"] == width, "wrong active interval")
            cursor += size
            counts.update(
                rows=size,
                segments=1,
                moved=obs["moves"],
                different=obs["distinct_tail_ids"],
                wide=int(obs["pad"] > 256),
            )
            if first and not obs["prompt"]:
                counts["first_decode_moves"] += obs["moves"]
            if obs["prompt"] and size == 110 and width == 2:
                counts["pairs55"] += 1
                counts["pairs55_different"] += obs["distinct_tail_ids"]
        need(cursor == len(call), "incomplete host call")
        reader.expect(0)
        if call[0][1]:
            first = False
        tails = tuple(-1 if last.get(s) == i else t for s, t in enumerate(tails))
    need(tails == (-1,) * WIDTH, "retained state")
    return dict(counts)


def read_waves(reader, data):
    reader.expect(0xC145)
    cases = {
        name: panel(reader, case["boundary"]) for name, case in sorted(data.items())
    }

    def total(known):
        return {
            key: sum(
                value[key]
                for name, value in cases.items()
                if (name not in host.HOLD) == known
            )
            for key in next(iter(cases.values()))
        }

    return {
        "by_wave": cases,
        "archive_shapes": total(True),
        "other_shapes": total(False),
        "schedule": sha(host.schedule(data)),
        "applied": sha(reader.raw[: reader.offset]),
        "submitted": sha(encode(data)),
        "model_loaded": False,
        "device": False,
        "state_values_computed": False,
        "performance_evidence": False,
    }
