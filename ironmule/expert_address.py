"""Plan a controlled experiment for a two-panel Q4_K reader.

Synthesize an affine offset from a pointer already needed by the first
copy. Keep the old row base on a masked lane, even when the device would
zero-fill the destination without reading it. Selection has no run rights.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product

from ._experience_store import encode, sha
from .expert_transfer import require

PARENT = "4ae2e28d8cf61d3ed557cc33abdb539088b6c450d8bbc8445b741beebdacf24c"
FACTORS = ("relative", "adjacent", "reverse")


@dataclass(frozen=True)
class Offset:
    column: int
    panel: int

    def __post_init__(self):
        require(all(type(k) is int and -2 <= k <= 2 for k in (self.column, self.panel)))

    def at(self, col, span):
        return self.column * col + self.panel * span

    def record(self):
        return [self.column, self.panel]


@dataclass(frozen=True)
class Address:
    anchor: Offset
    present: Offset
    missing: Offset

    def __post_init__(self):
        require(
            all(type(k) is Offset for k in (self.anchor, self.present, self.missing))
        )

    def index(self, column, span, valid):
        require(
            type(span) is int
            and type(column) is int
            and 0 <= column < span <= 4096
            and type(valid) is bool
        )
        a = self.anchor.at(column, span)
        return a + (self.present if valid else self.missing).at(column, span)

    def valid(self):
        # Equality of integer coefficients proves the offsets for arbitrary
        # widths. The anchor must be within the first, always complete panel.
        if self.anchor.panel != 0 or self.anchor.column not in (0, 1):
            return False
        return all(
            (self.anchor.column + suffix.column, self.anchor.panel + suffix.panel)
            == goal
            for suffix, goal in ((self.present, (1, 1)), (self.missing, (0, 0)))
        )

    def record(self):
        return {k: getattr(self, k).record() for k in ("anchor", "present", "missing")}


def synthesize():
    """Enumerate both branches, then prefer reusing an existing formed address."""
    terms = tuple(Offset(i, j) for i, j in product(range(-2, 3), repeat=2))
    feasible = []
    seen = 0
    for items in product(terms, repeat=3):
        expr = Address(*items)
        seen += 1
        if expr.valid():
            feasible.append(expr)
    require(len(feasible) == 2)
    result = min(feasible, key=lambda p: (p.anchor.column != 1, p.present.column != 0))
    return result, {
        "examined": seen,
        "legal": [v.record() for v in feasible],
        "selected": result.record(),
    }


def prove(expr):
    require(type(expr) is Address and expr.valid())
    visits = Counter()
    for other in range(1, 9):
        for k in range(8):
            writes = set()
            reads = set()
            for tid in range(144):
                part, col = divmod(tid, 72)
                base = 2 * k + part
                anchor = expr.anchor.at(col, 72)
                require(0 <= anchor < 72)
                for panel in range(2):
                    valid = col < 9 * (other if panel else 8)
                    old = panel * 72 + col if valid else 0
                    actual = col if panel == 0 else expr.index(col, 72, valid)
                    require(actual == old and 0 <= actual < 9 * (8 + other))
                    dst = panel * 144 + part * 72 + col
                    require(dst not in writes)
                    writes.add(dst)
                    if valid:
                        require((base, actual) not in reads)
                        reads.add((base, actual))
                    visits["valid" if valid else "masked"] += 1
            require(
                writes == set(range(288))
                and reads == set(product((2 * k, 2 * k + 1), range(9 * (8 + other))))
            )
    return dict(visits)


def cohort(book):
    require(type(book) is dict and sha(encode(book) + b"\n") == PARENT)
    rows = book["labels"]
    chosen = tuple(sorted(k for k, v in rows.items() if v["veto"] == ["lead_pair"]))
    require(
        len(chosen) == 8
        and all(
            rows[k]["action"] == k
            and rows[k]["pressure"] <= 0
            and rows[k]["lead"][0] >= 0 > rows[k]["lead"][1]
            and min(rows[k]["sites"]) > 0
            for k in chosen
        )
    )
    return chosen


def plan(book):
    arms = cohort(book)
    controls = [book["details"][k] for k in arms]
    steps = [item for c in controls for item in c["scheduled"]["pair"]]
    require(
        len(steps) == 16
        and all(
            t["before"] == 0 and t["first"] <= t["last"] < t["header"] for t in steps
        )
    )
    expr, search = synthesize()
    variants = {
        str(mask): [s for i, s in enumerate(FACTORS) if mask & (1 << i)]
        for mask in range(8)
    }
    return {
        "source": PARENT,
        "controls": list(arms),
        "treatments": variants,
        "address": search,
        "proof": prove(expr),
        "trials": len(arms) * (len(variants) - 1),
        "initial_worst_lead": min(t["lead"] for t in steps),
        "hypothesis": "reduce_the_lifetime_of_simultaneous_copy_and_header_addresses",
        "qualification": "both_original_control_paths_and_exact_output_required",
        "grant": False,
        "device": False,
        "service": False,
        "cause": None,
        "ttft": None,
    }
