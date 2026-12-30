"""Search Q4_K packet permutations and bind two work distributions.

Every packet is 16 bytes. A bank check is for one 128-byte subtransaction,
never a latency or throughput claim. All computations are pure and local.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from . import expert_dot_program as dot
from . import expert_width_budget as work
from ._experience_store import encode, sha

ACTIVE = (1, 2)
PACKETS = 9
ROWS = 128
COPY = 8
SLAB = ROWS * PACKETS
SHARED = 18720
OFFSET = 16


def _check(ok):
    if not ok:
        raise ValueError("invalid expert packet schedule")


@dataclass(frozen=True, slots=True, order=True)
class Layout:
    separate: bool
    first: bool
    add: bool
    mask: int
    shift: int

    def __post_init__(self):
        _check(
            all(type(v) is bool for v in (self.separate, self.first, self.add))
            and type(self.mask) is int
            and 0 <= self.mask < 8
            and type(self.shift) is int
            and 0 <= self.shift < 5
        )

    def wire(self):
        return [self.separate, self.first, self.add, self.mask, self.shift]

    @property
    def pitch(self):
        return 8 if self.separate else 9

    @property
    def head(self):
        return (
            1 if self.separate else 9,
            0 if self.first else (1024 if self.separate else 8),
        )

    @property
    def offset(self):
        return (ROWS if self.separate else 1) if self.first else 0

    def slot(self, row, packet):
        _check(
            type(row) is type(packet) is int
            and 0 <= row < ROWS
            and 0 <= packet < PACKETS
        )
        if packet == 0:
            stride, start = self.head
            return stride * row + start
        delta = (row >> self.shift) & self.mask
        word = packet - 1
        index = (word + delta) & 7 if self.add else word ^ delta
        return self.pitch * row + self.offset + index

    def priority(self):
        # Prefer fewer explicit index operations, then fewer displacements.
        return (
            int(bool(self.mask)) * (1 + int(self.add) + int(bool(self.shift))),
            self.offset,
            self.add,
            self.shift,
            self.mask,
        )


def _cost(mapping):
    """Check all write and read waves independently of the expert IDs."""
    _check(
        len(mapping) == ROWS
        and all(len(row) == 9 for row in mapping)
        and sorted(v for row in mapping for v in row) == list(range(SLAB))
    )
    words = []
    for base in range(0, ROWS, COPY):
        # Header producers and all consumers read consecutive groups of
        # eight physical rows. A payload copy spans eight packets of one row.
        rows = mapping[base : base + COPY]
        words.extend(zip(*rows, strict=True))
        words.extend(row[1:] for row in rows)
    _check(len(words) == 272)
    return sum(COPY - len({x % 8 for x in wave}) for wave in words)


@lru_cache(maxsize=1)
def _search():
    profiles = {}
    for args in product(
        (False, True), (False, True), (False, True), range(8), range(5)
    ):
        shape = Layout(*args)
        table = tuple(
            tuple(shape.slot(i, k) for k in range(PACKETS)) for i in range(ROWS)
        )
        if table not in profiles or shape.priority() < profiles[table].priority():
            profiles[table] = shape
    best = {}
    histogram = Counter()
    for table, shape in profiles.items():
        score = _cost(table)
        histogram[score] += 1
        if not score and (
            shape.separate not in best
            or shape.priority() < best[shape.separate].priority()
        ):
            best[shape.separate] = shape
    _check(len(best) == 2 and OFFSET + SLAB * 16 <= SHARED)
    return tuple(best[k] for k in (False, True)), tuple(sorted(histogram.items()))


def layouts():
    return _search()[0]


@dataclass(frozen=True, slots=True)
class Assignment:
    column: int
    physical: int
    gate: bool
    write: bool


@dataclass(frozen=True, slots=True)
class Distribution:
    planes: int

    def __post_init__(self):
        _check(type(self.planes) is int and self.planes in (1, 2))

    @property
    def owners(self):
        return ROWS // self.planes

    def outputs(self, tid, width):
        _check(
            type(width) is int
            and width in ACTIVE
            and type(tid) is int
            and 0 <= tid < work.THREADS
        )
        column, slot = divmod(tid, self.owners)
        if column >= width:
            return ()
        if self.planes == 2:
            return (
                Assignment(column, slot, False, True),
                Assignment(column, slot + 64, True, False),
            )
        block, part = divmod(slot, 32)
        row = block * 16 + part % 16
        gate = part >= 16
        return (Assignment(column, row + 64 * int(gate), gate, not gate),)

    def audit(self, width):
        _check(type(width) is int and width in ACTIVE)
        groups = [self.outputs(t, width) for t in range(work.THREADS)]
        active = [i for i, g in enumerate(groups) if g]
        _check(active == list(range(width * self.owners)) and len(active) % 32 == 0)
        expected = [(k, i) for k in range(width) for i in range(ROWS)]
        actual = [(v.column, v.physical) for g in groups for v in g]
        _check(sorted(actual) == expected)
        for t in active:
            for v in groups[t]:
                _check(v.gate == (v.physical >= 64) and v.write != v.gate)
                if v.write:
                    partner = groups[t ^ 16][0] if self.planes == 1 else groups[t][1]
                    _check(
                        partner.gate
                        and partner.column == v.column
                        and partner.physical == v.physical + 64
                    )
        for i in range(0, len(active), 32):
            _check(len({groups[i + k][0].column for k in range(32)}) == 1)
            for s in range(i, i + 32, 8):
                for views in zip(*groups[s : s + 8], strict=True):
                    rows = [v.physical for v in views]
                    _check(
                        rows[0] % 8 == 0 and rows == list(range(rows[0], rows[0] + 8))
                    )
        return sha(encode(actual))

    def account(self, width):
        """Requested bytes if the compiler implements the declared loads."""
        self.audit(width)
        base = work.Scope(width)
        inputs = base.inputs()
        weights = inputs["packed_weights"] + inputs["weight_headers"]
        lanes = work.ROWS * width
        activation = inputs["activation"] * (self.owners // 32)
        return {
            "global_input": sum(inputs.values()) - inputs["activation"] + activation,
            "global_output": lanes * 4,
            "shared_read": weights * width + lanes * 4,
            "shared_write": weights + inputs["destination"],
            "activation": activation,
            "weight": weights,
        }


@dataclass(frozen=True, slots=True)
class Program:
    code: int
    shared: int
    planes: int

    def __post_init__(self):
        _check(
            type(self.code) is type(self.shared) is int
            and self.code in (0, 1)
            and self.shared in (0, 1)
        )
        Distribution(self.planes)

    def wire(self):
        return [self.code, self.shared, self.planes]

    @property
    def key(self):
        return str((self.planes - 1) * 4 + 2 * self.shared + self.code)

    @property
    def layout(self):
        return layouts()[self.shared]

    @property
    def reduction(self):
        return dot.programs()[self.code]

    @property
    def workers(self):
        return Distribution(self.planes)


def programs():
    options = tuple(Program(k, l, b) for b, l, k in product((1, 2), range(2), range(2)))
    _check(tuple(v.key for v in options) == tuple(map(str, range(8))))
    return options


def manifest():
    choices, hist = _search()
    return {
        "definitions": 320,
        "distinct": sum(n for _, n in hist),
        "conflicts": [list(row) for row in hist],
        "header_start_bytes": OFFSET,
        "used_bytes": OFFSET + SLAB * 16,
        "shared_bytes": SHARED,
        "addresses": [v.wire() for v in choices],
        "reductions": dot.report(),
        "programs": {v.key: v.wire() for v in programs()},
        "plans": {
            str(b): {
                str(w): {
                    "lanes": Distribution(b).audit(w),
                    "bytes": Distribution(b).account(w),
                }
                for w in ACTIVE
            }
            for b in (1, 2)
        },
        "device": False,
        "service": False,
        "grant": False,
    }
