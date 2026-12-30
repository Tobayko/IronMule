"""Evaluate the full schedule x launch-bound grid in an isolated study.

No count is converted to time. Equal generated programs are retained as
planned treatment comparisons but can never count as separate evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import matrix_experiment

CONTROL = ("original", "scheduled", "windowed")
PAIRS = ((0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5))
WORK = ("main", "stress", "main_reduction", "stress_reduction")


def _check(ok):
    if not ok:
        raise ValueError("unverified fragment study")


@dataclass(frozen=True)
class Outcome:
    name: str
    body: str
    layout: int
    ahead: bool
    algorithm: int
    bound: int
    registers: int
    peak: int
    allocation: int
    sites: int
    work: tuple[int, int, int, int]
    waves: int
    bank_rounds: int
    extra_read_words: int
    windows: tuple[tuple[int, int], ...]
    late: int
    local_access: bool
    verified: bool

    def __post_init__(self):
        _check(
            type(self.name) is str and 0 < len(self.name) <= 64 and self.name.isalnum()
        )
        _check(
            type(self.body) is str
            and len(self.body) == 64
            and all(t in "0123456789abcdef" for t in self.body)
        )
        for v in (self.ahead, self.local_access, self.verified):
            _check(type(v) is bool)
        for v, n in (
            (self.layout, 1),
            (self.algorithm, 2),
            (self.bound, 2),
            (self.registers, 255),
            (self.peak, 255),
            (self.allocation, 101376),
            (self.sites, 1200),
            (self.waves, 2**32),
            (self.bank_rounds, 2**32),
            (self.extra_read_words, 2**32),
            (self.late, 8),
        ):
            _check(type(v) is int and 0 <= v <= n)
        _check(
            0 < self.peak <= self.registers
            and self.bound > 0
            and self.allocation > 0
            and self.sites > 0
            and self.sites % 8 == 0
            and self.waves > 0
            and self.extra_read_words % 256 == 0
        )
        _check(self.blocks >= 1)
        _check(
            type(self.work) is tuple
            and len(self.work) == 4
            and all(type(v) is int and 0 < v < 2**53 for v in self.work)
        )
        _check(
            self.work[2] < self.work[0]
            and self.work[3] < self.work[1]
            and self.work[2] == 8 * self.work[3]
        )
        _check(type(self.windows) is tuple and len(self.windows) == 8)
        for w in self.windows:
            _check(
                type(w) is tuple
                and len(w) == 2
                and all(type(n) is int and n >= 0 for n in w)
            )
        _check(
            self.windows[0] == (0, 0)
            and sum(w[0] for w in self.windows) <= 128
            and sum(w[1] for w in self.windows) <= 1024
        )

    @property
    def blocks(self):
        return matrix_experiment.sm86(self.registers, self.allocation)[
            "modeled_block_limit"
        ]

    @property
    def overlap(self):
        return all(
            w == ((16, 128) if self.ahead and i else (0, 0))
            for i, w in enumerate(self.windows)
        )

    @property
    def measures(self):
        return dict(zip(WORK, self.work, strict=True)) | {
            "registers": self.registers,
            "peak": self.peak,
            "blocks": self.blocks,
            "sites": self.sites,
            "allocation": self.allocation,
            "waves": self.waves,
            "bank_rounds": self.bank_rounds,
            "late_headers": self.late,
            "extra_words": self.extra_read_words,
            "staged_mmas": sum(v[0] for v in self.windows),
            "staged_fmas": sum(v[1] for v in self.windows),
        }


def _minus(a, b):
    _check(set(a) == set(b))
    return {k: a[k] - b[k] for k in a}


def contrast(left, right):
    _check(left.layout == right.layout)
    return {
        "from": left.name,
        "to": right.name,
        "same": left.body == right.body,
        "delta": _minus(right.measures, left.measures),
    }


def _reasons(v):
    return [
        reason
        for reason, issue in (
            ("incomplete", not v.verified),
            ("local_access", v.local_access),
            ("extra_reads", v.extra_read_words > 0),
            ("lost_window", not v.overlap),
        )
        if issue
    ]


def _judge(candidate, parent, direct):
    veto = _reasons(candidate)
    if candidate.registers > 128 or candidate.blocks < 2:
        veto.append("one_block")
    records = {}
    for role, ref in (("matched", parent), ("direct", direct)):
        delta = contrast(ref, candidate)
        losers = [k for k in WORK if delta["delta"][k] > 0]
        if _reasons(ref):
            losers.append("control")
        if candidate.registers >= ref.registers:
            losers.append("registers")
        if delta["same"]:
            losers.append("identical")
        veto.extend(role + "_" + s for s in losers)
        records[role] = delta
    return {"comparisons": records, "vetoes": veto, "structural_hit": not veto}


def assess(cells):
    """Row order per parent: original, bound, schedule, both, window, bounded window."""
    _check(
        type(cells) is tuple
        and len(cells) == 4
        and all(
            type(row) is tuple
            and len(row) == 6
            and all(type(t) is Outcome for t in row)
            for row in cells
        )
    )
    _check(len({v.name for row in cells for v in row}) == 24)
    seen = {}
    panels = {}
    for row in cells:
        parent = row[0]
        key = parent.layout, parent.ahead
        _check(
            key not in panels
            and parent.registers > 128
            and parent.blocks == 1
            and not _reasons(parent)
        )
        panels[key] = row
        for i, v in enumerate(row):
            _check(
                (v.layout, v.ahead) == key
                and v.allocation == parent.allocation
                and (v.algorithm, v.bound) == (i // 2, i % 2 + 1)
            )
            signature = (key, v.measures, v.windows, v.local_access, v.verified)
            _check(seen.setdefault(v.body, signature) == signature)
    groups = {}
    decisions = {}
    for (layout, _), row in panels.items():
        parent = row[0]
        direct = panels[layout, False][0]
        effects = [contrast(row[a], row[b]) for a, b in PAIRS]
        interactions = [
            _minus(effects[b]["delta"], effects[a]["delta"])
            for a, b in ((0, 3), (3, 6))
        ]
        groups[parent.name] = {"effects": effects, "interactions": interactions}
        for v in row[1:]:
            decisions[v.name] = _judge(v, parent, direct)
    return {
        "groups": groups,
        "decisions": decisions,
        "distinct_bodies_including_controls": len(seen),
        "hits": [k for k, r in decisions.items() if r["structural_hit"]],
        "device_execution": False,
        "time_change": None,
        "g2": False,
        "adopt": False,
    }
