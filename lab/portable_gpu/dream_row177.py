"""Plan a tagged CPU expert graph from validated applied microbatch metadata."""

import json
import struct
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_cache145 as cache
from . import dream_cache148_memory as archive
from .dream_match import need

INPUTS = {
    k: (archive.INPUTS | archive.PINS)[k]
    for k in ("scheduler142.json", "splits142.bin", "cells145.bin")
}
FAULTS = {2: "within", 3: "seam", 4: "down_only", 5: "routing_only", 6: "interleaved"}


@dataclass(frozen=True)
class Segment:
    ordinal: int
    label: str
    call: int
    rows: tuple
    tags: tuple

    def outputs(self):
        return tuple(j for j, r in enumerate(self.rows) if r[2])

    def pair(self):
        return (
            len(self.rows) == 110
            and self.outputs() == (54, 109)
            and self.rows[55][1] == 0
        )


def segments(inputs):
    need({k: sha(v) for k, v in inputs.items()} == INPUTS, "unrelated applied rows")
    data = json.loads(inputs["scheduler142.json"])
    waves = cache.read_waves(cache.Reader(inputs["cells145.bin"]), data)
    split = cache.Reader(inputs["splits142.bin"])
    result = []
    for label, case in sorted(data.items()):
        panel = waves["by_wave"][label]
        total = 0
        for i, call in enumerate(case["boundary"]):
            start = 0
            active = list(dict.fromkeys(r[0] for r in call))
            for width in cache.host.check.decode.groups(active):
                n = width * len(call) // len(active)
                split.expect(n)
                rows = tuple(map(tuple, call[start : start + n]))
                need(
                    0 < n <= 512 and len(rows) == n and any(r[2] for r in rows),
                    "empty segment",
                )
                # A precommitted non-repeating 9-bit tag per submitted position.
                # Hash includes output flags and the original sequence/position.
                seed = int(sha(encode([label, i, start, rows]))[:8], 16)
                stride = ((seed >> 9) | 1) & 511
                tags = tuple((seed + j * stride) & 511 for j in range(n))
                result.append(Segment(len(result), label, i, rows, tags))
                total += 1
                start += n
            need(start == len(call), "incomplete split")
            split.expect(0)
        need(total == panel["segments"], "wrong panel")
    need(
        split.offset == len(split.raw)
        and len(result) == 847
        and sum(m.pair() for m in result) == 12
        and sum(len(m.rows) for m in result) == 10975,
        "coverage",
    )
    return result


def trials(groups):
    for segment in groups:
        yield segment, 0
        if len(segment.outputs()) < len(segment.rows):
            yield segment, 1
    for segment in groups:
        if segment.pair():
            for kind in FAULTS:
                yield segment, kind


def schedule(groups):
    def words():
        yield 0xC177
        yield sum(1 for _ in trials(groups))
        for s, kind in trials(groups):
            yield from (s.ordinal, kind, len(s.rows), len(s.outputs()))
            yield from s.tags
            yield from s.outputs()

    values = list(words())
    return struct.pack(f"<{len(values)}H", *values)
