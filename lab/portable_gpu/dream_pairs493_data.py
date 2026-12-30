"""Select complete expert groups without inspecting a candidate's results."""

from dataclasses import dataclass
from struct import Struct, pack

import numpy as np

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import sha

from . import dream_pairs484_oracle as direct
from .dream_match import need

MISSING = 0xFFFFFFFF
DESCRIPTOR = Struct("<23I")
QUANTIZED = 16 * 144


@dataclass(frozen=True)
class Case:
    n: int
    e: int
    low: int
    first: int
    second: int
    labels: tuple
    graph: int
    layer: int
    legacy: bool = False

    @property
    def width(self):
        return len(self.labels)

    def label(self):
        return "legacy" if self.legacy else "pair" if self.width > 8 else "single"

    def header(self):
        width = self.width
        need(
            2 <= self.n <= 256
            and 0 <= self.e < 256
            and 0 <= self.low <= 8 * self.n - width
            and width <= min(self.n, 16)
            and 0 <= self.first < self.n + 256
            and (
                0 <= self.second < self.n + 256 if width > 8 else self.second == MISSING
            )
            and self.first != self.second
            and (width <= 8 or not self.legacy)
            and len(set(self.labels)) == width
            and all(type(i) is int and 0 <= i < 8 * self.n for i in self.labels),
            "bad routing sample",
        )
        return DESCRIPTOR.pack(
            self.n * 8,
            self.e,
            self.low,
            self.first,
            self.second,
            width,
            int(self.legacy),
            *self.labels,
            *([MISSING] * (16 - width)),
        )

    def info(self):
        return {
            "graph": self.graph,
            "layer": self.layer,
            "n": self.n,
            "width": self.width,
            "mode": self.label(),
            "header": sha(self.header()),
        }


def cases(graph, program):
    """Retain the complete routing permutation within each layer."""
    n = direct.SIZES[graph]
    need(
        program[:8] == pack("<2I", 0x34384D49, n)
        and len(program) == 8 + 3 * n * (8 + QUANTIZED),
        "different program",
    )
    for layer in range(3):
        at = 8 + layer * n * (8 + QUANTIZED)
        routing = program[at : at + n * 8]
        hist = expert_tiles.from_ranks(routing)
        rows = expert_table.reference(hist)
        columns = sorted(range(len(routing)), key=routing.__getitem__)
        starts = {
            (expert, start): i
            for i, (expert, start, end, _) in enumerate(rows)
            if end > start
        }
        for first, (expert, low, hi, d) in enumerate(rows):
            if d > 8:
                continue
            right = MISSING
            if d >= 1:
                right = starts[expert, hi]
                need(
                    rows[right] == (expert, hi, hi + d, d + 8) and hi - low == 8,
                    "bad partner",
                )
                hi += d
            labels = tuple(columns[low:hi])
            need(all(routing[k] == expert for k in labels), "expert mismatch")
            yield Case(n, expert, low, first, right, labels, graph, layer)


def choose(programs):
    """Two origins per width plus one instance in each short-pair graph."""
    need(len(programs) == len(direct.SIZES), "missing graph")
    classified = {}
    anchors = set()
    result = []
    for i, program in enumerate(programs):
        for case in cases(i, program):
            origin = (case.graph, case.layer)
            seen = classified.setdefault(case.width, set())
            key = (i, case.width)
            additional = i < 3 and key not in anchors
            trial = len(seen) < 2 and origin not in seen
            if trial:
                seen.add(origin)
            if additional:
                anchors.add(key)
            if trial or additional:
                result.append(case)
    need(
        set(classified) == set(range(17)) and len(set(result)) == len(result),
        "missing width",
    )
    return result


def corners():
    result = []
    for width in range(17):
        for edge in range(2):
            n = 256 if edge else max(16, width)
            col = n * 8
            low = col - width if edge else 0
            e = 255 if edge else 0

            def tile(x, y, tail=n + e):
                seam = (x + 7) // 8
                return seam if 8 * seam < y else tail

            first = tile(low, low + min(width, 8))
            other = tile(low + 8, low + width) if width > 8 else MISSING
            labels = tuple((col - 1 - 5 * j) % col for j in range(width))
            yield Case(n, e, low, first, other, labels, -1, edge)
            if width <= 8:
                result.append(Case(n, e, low, first, other, labels, -1, edge, True))
    yield from result


def fixture(case):
    """Known analytic values differ by bank, row and column."""
    need(case.graph == -1, "unregistered synthetic input")
    raw = case.header()
    if not case.width:
        return raw, b""
    q = np.empty((2, 512, 8, 36), dtype="<u4")
    q[:, :, :, 0] = 0x3C003C00
    q[:, :, :, 1:3] = 0x01010101
    q[:, :, :, 3] = 0x11111111
    v = 1 + (11 * np.arange(1024, dtype=np.int32) + 4 * case.layer) % 15
    q[:, :, :, 4:] = (v.astype("<u4") * np.uint32(0x11111111)).reshape(2, 512, 1, 1)
    y = np.full((16, case.width, 36), 0x3C003C00, dtype="<u4")
    samples = np.arange(case.width, dtype=np.int32) - 8
    yy = y.view("i1")
    yy[:, :, 16:] = samples.reshape(1, -1, 1)
    result = ((32 * samples[:, None] * v[None, :] - 1) * 64).astype("<f4")
    return raw + q.tobytes() + y.tobytes(), result.tobytes()


def real(case, program, expected, planes):
    """Recover the independent fused reference in original expert rank order."""
    need(case.graph >= 0 and not case.legacy and 0 <= case.layer < 3, "wrong input")
    raw = case.header()
    if not case.width:
        need(planes == b"", "unnecessary weights")
        return raw, b""
    n = case.n
    at = 8 + case.layer * n * (8 + QUANTIZED) + n * 8
    q = np.frombuffer(program, dtype="u1", count=n * QUANTIZED, offset=at).reshape(
        n, 16, 144
    )
    tokens = [k // 8 for k in case.labels]
    need(
        len(planes) == 2 * direct.SLAB and len(set(tokens)) == case.width,
        "malformed bank",
    )
    chosen = q[tokens].transpose(1, 0, 2).tobytes()
    values = np.frombuffer(expected, dtype="<u4").reshape((3, 8 * n, 1024, 2))
    answer = values[case.layer, list(case.labels), :, 1]
    need(
        answer.shape == (case.width, 1024) and np.isfinite(answer.view("<f4")).all(),
        "wrong reference",
    )
    return raw + planes + chosen, answer.tobytes()


def batch(records):
    need(0 < len(records) <= 12, "batch bound")
    return pack("<4sI", b"PG93", len(records)) + b"".join(records)
