"""Bind recorded tagged-producer output to every physical reader group."""

from collections import Counter
from dataclasses import dataclass

from ironmule import expert_binding
from ironmule._experience_store import encode, sha

from . import dream_lanes510_verify as producer
from . import dream_pairs493_data as reader
from .dream_match import need
from .dream_pairs494_counters import same

KINDS = ("single", "pair")
BATCH = 12


@dataclass(frozen=True)
class Layer:
    index: int
    cases: tuple[reader.Case, ...]

    def batches(self):
        for kind in KINDS:
            selected = [c for c in self.cases if c.label() == kind]
            for i in range(0, len(selected), BATCH):
                yield kind, tuple(selected[i : i + BATCH])

    def record(self):
        widths = Counter(c.width for c in self.cases)
        batches = list(self.batches())
        slots = sum(2 if c.width > 8 else 1 for c in self.cases)
        need(self.cases and slots == self.cases[0].n + 256, "missing descriptor")
        return {
            "index": self.index,
            "graph": self.index // 3,
            "layer": self.index % 3,
            "order": sha(b"".join(c.header() for c in self.cases)),
            "work": sha(
                encode(
                    [
                        [kind, len(items), sha(b"".join(c.header() for c in items))]
                        for kind, items in batches
                    ]
                )
            ),
            "widths": [widths[i] for i in range(17)],
            "batches": len(batches),
            "ctas": slots * 8,
            "assigned": sum(v * k for k, v in widths.items()),
            "idle": widths[0],
            "groups": len(self.cases),
            "pairs": sum(v for k, v in widths.items() if k > 8),
            "singles": sum(v for k, v in widths.items() if 0 < k <= 8),
        }


def join(index, ids, output, expected, observed):
    need(
        type(index) is int and index >= 0 and type(ids) is bytes,
        "invalid routing metadata",
    )
    response = producer.audit("tagged", ids, output)
    same(response, expected)
    n = response["n"]
    origin = observed["identity"]
    need(
        origin["index"] == index
        and origin["layer"] == index % 3
        and origin["ids"] == response["ids"]
        and origin["map"] == response["map"]
        and n == origin["n"],
        "different graph",
    )
    start = len(output) - (80 * n + 4096)
    table_at = start + 64 * n
    parts = expert_binding.bind(
        ids,
        output[start:table_at],
        output[table_at:],
        producer.LAYOUT,
        expected_ids=origin["ids"],
        expected_order=response["permutation"],
        expected_table=response["table"],
    )
    layer = Layer(
        index,
        tuple(
            reader.Case(
                n,
                item.expert,
                item.low,
                item.first,
                item.second if item.second is not None else reader.MISSING,
                item.labels,
                index // 3,
                index % 3,
            )
            for item in parts
        ),
    )
    doc = layer.record()
    need(
        doc["assigned"] == len(ids)
        and doc["pairs"] == response["grouped"] == observed["groups"]
        and doc["idle"] == response["empty"]
        and doc["singles"] == observed["singles"],
        "changed pair plan",
    )
    return layer


def summary(records):
    need(type(records) is list and len(records) == 159, "expected all graph layers")
    keys = ("ctas", "assigned", "idle", "groups", "pairs", "singles", "batches")
    totals = Counter()
    for i, rec in enumerate(records):
        widths = rec["widths"]
        need(
            (rec["index"], rec["graph"], rec["layer"]) == (i, i // 3, i % 3)
            and len(widths) == 17
            and all(type(v) is int and v >= 0 for v in widths)
            and sum(widths) == rec["groups"]
            and widths[0] == rec["idle"]
            and sum(widths[1:9]) == rec["singles"]
            and sum(widths[9:]) == rec["pairs"]
            and sum(j * v for j, v in enumerate(widths)) == rec["assigned"]
            and rec["ctas"]
            == rec["assigned"] + 2048
            == (sum(widths) + rec["pairs"]) * 8
            and rec["batches"]
            == sum(
                (n + BATCH - 1) // BATCH for n in (sum(widths[:9]), sum(widths[9:]))
            ),
            "inconsistent layer coverage",
        )
        totals.update({k: rec[k] for k in keys})
    need(
        (
            totals["ctas"],
            totals["assigned"],
            totals["idle"],
            totals["singles"],
            totals["pairs"],
        )
        == (410808, 85176, 31519, 12846, 3493),
        "unmatched inventory",
    )
    return dict(totals)
