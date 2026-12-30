"""Synthesize a finite CUDA slab-address program from checked tile traces.

Only the schedule's address recurrence is synthesized here. The original
copy, dot product and activation programs stay fixed. Word indices are
unsigned, but the proof rejects even transient wraparound. Counting work
in this grammar does not predict the optimizer or GPU time.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm

from . import tile_flow
from . import tile_pipeline as rules

LIMIT = (1 << 31) - 1
OPS = ("xor", "minus", "plus", "or", "and")
CYCLES = ("paired", "carry_xor", "carry_minus")


def _need(value, reason):
    if not value:
        raise ValueError(reason)


@dataclass(frozen=True)
class Move:
    """One bounded word operation on the previous word offset."""

    op: str
    word: int
    left: bool

    def __post_init__(self):
        _need(type(self.op) is str and self.op in OPS, "invalid circuit")
        _need(
            type(self.left) is bool and (not self.left or self.op == "minus"),
            "invalid order",
        )
        _need(type(self.word) is int and 0 <= self.word <= LIMIT, "invalid literal")

    def apply(self, position):
        _need(type(position) is int and 0 <= position <= LIMIT, "invalid cursor")
        a, b = (self.word, position) if self.left else (position, self.word)
        if self.op == "xor":
            out = a ^ b
        elif self.op == "minus":
            out = a - b
        elif self.op == "plus":
            out = a + b
        elif self.op == "and":
            out = a & b
        else:
            out = a | b
        _need(0 <= out <= LIMIT, "address overflow")
        return out

    def words(self):
        return [self.op, self.word, self.left]


def period(indices):
    _need(
        type(indices) is tuple
        and 1 <= len(indices) <= rules.DEPTH
        and all(type(item) is int and 0 <= item < 3 for item in indices),
        "slot trace",
    )
    for p in range(1, len(indices) + 1):
        if len(indices) % p == 0 and indices[:p] * (len(indices) // p) == indices:
            return p
    raise ValueError("unrepresentable cycle")


def common(paths):
    _need(
        type(paths) is tuple
        and 0 < len(paths) <= 16
        and all(type(p) is tile_flow.Path for p in paths),
        "unsupported group",
    )
    result = 1
    for p in paths:
        actions = p.schedule()
        rules.check(actions, rules.DEPTH, p.local.slots)
        for opcode in ("issue", "consume"):
            result = lcm(
                result, period(tuple(slot for op, _, slot in actions if op == opcode))
            )
    _need(result > 0 and rules.DEPTH % result == 0, "no symmetric group")
    return result


def search(span, indices):
    """Minimum-cost closed one-register circuits, one per operation.

    Include one-op signed-direction alternatives, Boolean combinations
    and a second stage if needed. Stop once there are two independent
    operation families at the same minimum depth. Failure to synthesize
    is a stop, never an implicit arbitrary selection.
    """
    _need(
        type(span) is int and 0 < span <= 65536 and span % 4 == 0, "unexpected stride"
    )
    p = period(indices)
    _need(indices[0] == 0 and p >= 2, "no recurrence to synthesize")
    points = tuple(span * x for x in indices[:p])
    target = points[1:] + points[:1]
    pool = sorted({0, span - 1, span + 1, span, 2 * span, 3 * span, *points})
    moves = tuple(
        Move(op, w, flip)
        for op in OPS
        for w in pool
        for flip in ((False, True) if op == "minus" else (False,))
    )
    layer = {points: ()}
    seen = matches = invalid = 0
    for size in (1, 2):
        paths = {}
        winners = {}
        for start, path in layer.items():
            for ins in moves:
                seen += 1
                try:
                    end = tuple(ins.apply(value) for value in start)
                except ValueError:
                    invalid += 1
                    continue
                proposal = (*path, ins)
                if end == target:
                    matches += 1
                    winners.setdefault(ins.op, proposal)
                else:
                    paths.setdefault(end, proposal)
        if len(winners) >= 2:
            return winners, {
                "seen": seen,
                "excluded": invalid,
                "matches": matches,
                "depth": size,
                "words": list(points),
                "paths": {k: [move.words() for move in v] for k, v in winners.items()},
            }
        layer = paths
    raise ValueError("no sufficiently diverse closed orbit")


@dataclass(frozen=True)
class Program:
    mode: str
    stride: int
    unroll: int
    origins: tuple[int, ...]
    change: tuple[Move, ...]

    def __post_init__(self):
        _need(type(self.mode) is str and self.mode in CYCLES, "instruction family")
        _need(
            type(self.stride) is int
            and 0 < self.stride <= 65536
            and self.stride % 4 == 0,
            "invalid span",
        )
        _need(type(self.unroll) is int and self.unroll in (1, 2), "loop shape")
        _need(
            type(self.origins) is tuple
            and len(self.origins) == self.unroll
            and self.origins[0] == 0
            and all(type(n) is int and n in (0, self.stride) for n in self.origins),
            "invalid start",
        )
        _need(
            type(self.change) is tuple and all(type(m) is Move for m in self.change),
            "invalid change",
        )
        if self.mode == "paired":
            _need(self.unroll == 2 and not self.change, "unexpected pair update")
        else:
            _need(
                self.unroll == 1
                and len(self.change) == 1
                and self.mode == "carry_" + self.change[0].op,
                "unexpected recurrence",
            )

    def absolute(self):
        pos = 0
        values = []
        for _ in range(rules.DEPTH // self.unroll):
            values.extend(pos + x for x in self.origins)
            for op in self.change:
                pos = op.apply(pos)
        _need(pos == 0, "cursor did not close")
        return tuple(values)

    def verify(self, path):
        _need(
            type(path) is tile_flow.Path
            and path.local.width == 8
            and self.stride == path.local.span,
            "wrong kernel geometry",
        )
        slots = path.local.slots
        _need(slots == 2 or self.mode == "paired", "single slot recurrence")
        timeline = path.schedule()
        proof = rules.check(timeline, rules.DEPTH, slots)
        bank = self.absolute()
        _need(
            len(bank) == rules.DEPTH
            and all(k % slots * self.stride == x for k, x in enumerate(bank)),
            "wrong slab",
        )
        # No operation reaches the padding for the leading live-column IDs.
        seen = set()
        trace = []
        for name, k, slot in timeline:
            if slot == -1:
                trace.append([name, k, None])
                continue
            start = path.local.width + bank[k]
            _need(
                4 * (start + self.stride) <= path.allocation
                and start % 4 == 0
                and 4 * (start + self.stride) <= path.local.dynamic
                and slot * self.stride == bank[k],
                "slot extent",
            )
            _need(
                (name, k) not in seen and name in ("issue", "consume"),
                "duplicate operation",
            )
            seen.add((name, k))
            trace.append([name, k, start])
        _need(len(seen) == 2 * rules.DEPTH, "lost operation")
        return {
            "mode": self.mode,
            "span": self.stride,
            "period": self.unroll,
            "offsets": list(self.origins),
            "change": [x.words() for x in self.change],
            "steps": trace,
            "lead": proof["lead"],
            "fences": proof["barriers"],
            "waits": proof["waits"],
            "launch": False,
            "elapsed_ns": None,
        }


def synthesize(path, repeat):
    _need(
        type(path) is tile_flow.Path
        and type(repeat) is int
        and repeat == 2
        and path.state in ("direct", "rotate", "ahead", "merged")
        and path.local.width == 8,
        "unsupported treatment",
    )
    slots = tuple(s for op, _, s in path.schedule() if op == "consume")
    span = path.local.span
    _need(repeat % period(slots) == 0, "asymmetric treatment")
    programs = [
        Program("paired", span, repeat, tuple(s * span for s in slots[:repeat]), ())
    ]
    scope = None
    if path.state in ("rotate", "merged"):
        found, scope = search(span, slots)
        _need(
            tuple(found) == ("xor", "minus") and scope["depth"] == 1,
            "unsupported synthesis",
        )
        programs.extend(
            Program("carry_" + op, span, 1, (0,), change)
            for op, change in found.items()
        )
    for item in programs:
        item.verify(path)
    return tuple(programs), scope
