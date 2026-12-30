"""Audit broadcast *values* as well as indices for a complete matrix tile.

The input producer order is taken from the global addressing contract. A
supplier must agree with the independent 16x8 accumulator layout, the exact
header bit provenance of both rounded factors, and all eight consuming
columns. The expected supply list never comes from the synthesizer.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_header294 as header
from .dream_match import need

LANES = tuple(range(256))


def _reference():
    sources = header.plan.reference()
    return tuple(
        tuple(
            tuple(
                tuple(32 + v for v in sources[q + 2 * h][8 * j : 8 * j + 6])
                for h in range(2)
            )
            for j in range(4)
        )
        for q in range(2)
    )


class Channels:
    def __init__(self, rows, mode):
        need(
            type(rows) is list
            and all(type(i) is int for i in rows)
            and sorted(rows) == list(range(16))
            and mode in ("warp_float2", "warp_half2"),
            "invalid wire layout",
        )
        self.rows = tuple(rows)
        self.packed = mode == "warp_half2"
        self.phases = (-1,) if self.packed else (0, 1)
        self.visits = set()
        self.routes = Counter()
        self.events = []
        self.table = {}
        self.reference = _reference()
        for q in range(2):
            for j, pair in enumerate(self.reference[q]):
                for phase in self.phases:
                    value = (
                        ("product", *pair)
                        if phase == -1
                        else ("expanded", phase, pair[phase])
                    )
                    need((q, value) not in self.table, "ambiguous rounded half")
                    self.table[q, value] = (q * 4 + j, phase)

    def transfer(self, supplier, words):
        """Bind one instruction to all CTA threads before updating coverage."""
        need(
            type(words) is tuple
            and len(words) == 2
            and type(supplier) is tuple
            and len(supplier) == 256
            and all(type(n) is int and 0 <= n < 32 for n in supplier),
            "broadcast needs a full warp-local source map",
        )
        q = supplier[0] & 1
        word = words[q]
        need(
            type(word) is tuple and (q, word) in self.table,
            "noncanonical rounded value",
        )
        group, phase = self.table[q, word]
        side = self.rows[supplier[0] // 2] // 8
        target = ("dm", group, side, phase)
        need(target not in self.visits, "duplicate channel")
        edges = []
        for t, peer in enumerate(supplier):
            dest_row = (t % 32) // 4 + 8 * side
            need(
                peer % 2 == q and self.rows[peer // 2] == dest_row,
                "wrong coefficient owner",
            )
            # One request here consumes a scale for two adjacent columns.
            # Both columns expand to two independent bias/scale terms.
            for j in (0, 1):
                edges.append((32 * (t // 32) + peer, group % 4, 2 * (t % 4) + j, phase))
        self.routes.update(edges)
        self.visits.add(target)
        self.events.append((target, supplier))
        return target

    def finish(self):
        expected = {
            ("dm", g, h, q) for g in range(8) for h in (0, 1) for q in self.phases
        }
        need(
            self.visits == expected
            and len(self.events) == len(expected)
            and len(self.routes) == 256 * 4 * 8 * len(self.phases)
            and set(self.routes.values()) == {1},
            "skipped component or unbalanced receiver",
        )
        # The total counts a packed pair once and both independent floats once each.
        return {
            "broadcasts": len(self.events),
            "words_per_cta": len(self.events) * 256,
            "unique_pairs": 256 * 4,
            "pair_consumers": 256 * 4 * 8,
            "scalar_components": 256 * 4 * 8 * 2,
            "logical_sources": len({v for _, v in self.events}),
            "assignment": sha(encode(sorted(self.events))),
            "coefficient_bits": sha(encode(self.reference)),
        }
