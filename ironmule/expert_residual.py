"""Decompose issue differences and infer necessary work savings.

The inputs are counts from two matched instruction traces. A site is
removed in all eight warps of each active block and in all four rounds.
This counterfactual assumes no change in routing, external work, control
flow, or allocation. There is deliberately no time or adoption estimate.
"""

from collections import Counter
from dataclasses import dataclass

from .expert_transfer import require


@dataclass(frozen=True)
class Residual:
    single: int
    grouped: int
    writer: int
    components: tuple

    def __post_init__(self):
        require(
            type(self.components) is tuple
            and len(self.components) == 6
            and all(
                type(i) is int
                for i in (*self.components, self.single, self.grouped, self.writer)
            )
            and min(self.single, self.grouped) >= 0
            and self.single + self.grouped > 0
        )
        require(
            (self.single or not any(self.components[:3]))
            and (self.grouped or not any(self.components[3:]))
        )

    @property
    def overhead(self):
        return sum(self.components) + self.writer

    def remaining(self, single, paired):
        require(all(type(i) is int and i >= 0 for i in (single, paired)))
        return self.overhead - 256 * (single * self.single + 2 * paired * self.grouped)

    def minimum(self, shared):
        require(type(shared) is bool)
        if self.overhead <= 0:
            return 0
        capacity = self.overhead - self.remaining(1, int(shared))
        if not capacity:
            return None
        return (self.overhead + capacity - 1) // capacity


def decompose(histogram, shapes, writer, expected):
    require(
        type(histogram) is dict
        and type(writer) is int
        and type(expected) is int
        and all(
            type(i) is int and 0 <= i <= 16 and type(n) is int and n > 0
            for i, n in histogram.items()
        )
        and len(shapes) == 17
    )
    paths = [0, 0]
    changes = [0] * 6
    for width, count in histogram.items():
        record = shapes[width]
        require(record["width"] == width)
        before, after = (record[k]["summary"] for k in ("parent", "trial"))
        part = int(width > 8)
        for group in (before, after):
            require(
                all(
                    type(group[k]) is int and group[k] >= 0
                    for k in ("issued", "front", "loop", "tail")
                )
                and group["issued"] == group["front"] + group["loop"] + group["tail"]
            )
        if not width:
            require(before["issued"] == after["issued"])
            continue
        paths[part] += count
        for i, k in enumerate(("front", "loop", "tail")):
            changes[part * 3 + i] += count * (after[k] - before[k])
    row = Residual(*paths, writer, tuple(changes))
    require(row.overhead == expected)
    return row


def explain(rows):
    require(rows and all(type(row) is Residual for row in rows))
    labels = (
        "single_front",
        "single_loop",
        "single_tail",
        "paired_front",
        "paired_loop",
        "paired_tail",
        "writer",
    )
    totals = Counter()
    for row in rows:
        totals.update(dict(zip(labels, (*row.components, row.writer), strict=True)))
    excess = sum(row.overhead for row in rows)
    require(totals.total() == excess)
    worst = max(totals, key=totals.get)
    targets = {}
    for mode in ("single", "both"):
        shared = mode == "both"
        costs = [row.minimum(shared) for row in rows]
        blocked = any(x is None for x in costs)
        target = None if blocked else max(costs)
        tests = {}
        if not blocked:
            for n in sorted({max(0, target - 1), target}):
                delta = [row.remaining(n, n * int(shared)) for row in rows]
                tests[str(n)] = {
                    "over": sum(d > 0 for d in delta),
                    "worst": max(delta),
                    "sum": sum(delta),
                }
            require(
                tests[str(target)]["worst"] <= 0
                and (not target or tests[str(target - 1)]["over"] > 0)
            )
        targets[mode] = {"sites": target, "counterfactual": tests}
    return {
        "terms": dict(totals),
        "single": sum(r.single for r in rows),
        "paired": sum(r.grouped for r in rows),
        "maps": len(rows),
        "over": sum(r.overhead > 0 for r in rows),
        "issued": excess,
        "bottleneck_in_counts": worst if totals[worst] > 0 else None,
        "minimum": targets,
        "next": "pause"
        if excess <= 0
        else (
            "reduce_repeated_single_path_work"
            if worst == "single_front"
            else "isolate_" + worst
        ),
        "device": False,
        "service": False,
        "ttft": None,
        "grant": False,
        "causal_latency": None,
    }
