"""Matched instruction experiments. No learned approval or device authority."""

from __future__ import annotations

from dataclasses import dataclass

from . import tile_tradeoff


def _check(test, reason):
    if not test:
        raise ValueError(reason)


@dataclass(frozen=True)
class Schedule:
    """One exact compiler outcome. Counts are for a complete fixed workload."""

    record: tile_tradeoff.Arm
    sites: int
    extra_words: int
    windows: tuple[tuple[int, int], ...]
    live_bytes: int
    missed_commits: int = 0

    def __post_init__(self):
        a = self.record
        _check(type(a) is tile_tradeoff.Arm and a.width == 8, "wrong block width")
        _check(
            type(self.sites) is int and 0 < self.sites <= 1200 and self.sites % 8 == 0,
            "bad site count",
        )
        _check(
            type(self.live_bytes) is int and 0 < self.live_bytes <= a.allocated,
            "bad live size",
        )
        _check(
            type(self.extra_words) is int
            and self.extra_words >= 0
            and not self.extra_words % 256
            and ("payload_words" in a.veto) == bool(self.extra_words),
            "unbound memory exception",
        )
        _check(
            type(self.missed_commits) is int
            and 0 <= self.missed_commits <= a.opportunities
            and ("overlap-order" in a.veto) == bool(self.missed_commits),
            "unreported lead deficit",
        )
        _check(
            type(self.windows) is tuple
            and len(self.windows) == 8
            and all(
                type(z) is tuple
                and len(z) == 2
                and type(z[0]) is int
                and type(z[1]) is int
                and 0 <= z[0] <= 64
                and 0 <= z[1] <= 512
                for z in self.windows
            ),
            "unknown staging window",
        )
        _check(
            sum(z[0] for z in self.windows) <= 64
            and sum(z[1] for z in self.windows) <= 512,
            "overlapping window counts",
        )

    @property
    def totals(self):
        a = self.record
        return {
            "sites": self.sites,
            "main": a.main_sites,
            "stress": a.stress_sites,
            "words": self.extra_words,
            "waves_per_cta": a.shared_issues,
            "bank_rounds_per_cta": a.pressure,
            "registers": a.regs,
            "allocated": a.allocated,
            "live": self.live_bytes,
            "waits": a.waits,
            "fences": a.fences,
            "late_headers": a.header_late,
            "issued_before_read": a.opportunities,
            "overlap_candidates": a.opportunities - self.missed_commits,
            "missed_commits": self.missed_commits,
            "window_dot": sum(x for x, _ in self.windows),
            "window_fma": sum(x for _, x in self.windows),
            "ceiling": a.limit["modeled_block_limit"],
        }

    @property
    def costs(self):
        return (*self.record.dimensions(), self.sites, self.missed_commits)


def difference(left, right):
    return {k: value - left[k] for k, value in right.items()}


def contrast(before, after):
    delta = difference(before.totals, after.totals)
    return {
        "from": before.record.name,
        "to": after.record.name,
        "delta": delta,
        "distinct": before.record.physical != after.record.physical,
        "lower_both": delta["main"] < 0 and delta["stress"] < 0,
    }


def compare(before, after, original):
    _check(
        (before.record.mode, before.record.allocated, before.live_bytes)
        == (after.record.mode, after.record.allocated, after.live_bytes)
        and original.record.mode == "direct",
        "schedule mismatch",
    )
    item = contrast(before, after)
    d = item["delta"]
    retained = all(
        x >= a and y >= b
        for (x, y), (a, b) in zip(after.windows, before.windows, strict=True)
    )
    blockers = list(after.record.blockers)
    for reason, test in (
        ("same_body", not item["distinct"]),
        ("ceiling", d["ceiling"] < 0),
        ("waves", d["waves_per_cta"] > 0),
        ("memory", d["words"] > 0),
        ("window_loss", not retained),
        ("main", d["main"] >= 0),
        ("stress", d["stress"] >= 0),
    ):
        if test:
            blockers.append(reason)
    return {
        **item,
        "vetoes": blockers,
        "fewer_instructions_and_checks_passed": not blockers,
        "parent_vetoes": before.record.blockers,
        "retained_windows": retained,
        "risk": [k for k in ("registers", "sites", "late_headers") if d[k] > 0],
        "direct": contrast(original, after),
        "gpu_evidence": False,
    }


def frontier(records):
    _check(type(records) is tuple and records, "missing programs")
    batches = {}
    available = {}
    blocked = {}
    names = set()
    for rec in records:
        a = rec.record
        _check(a.name not in names, "repeated logical configuration")
        names.add(a.name)
        if a.physical in batches:
            other = batches[a.physical][0]
            _check(
                other.totals == rec.totals
                and other.windows == rec.windows
                and other.record.mode == rec.record.mode
                and other.record.blockers == a.blockers,
                "same program, different observations",
            )
        batches.setdefault(a.physical, []).append(rec)
        if a.blockers:
            blocked[a.name] = a.blockers
        else:
            available.setdefault(a.physical, rec)
    weak = {}
    for x in available.values():
        weak[x.record.name] = [
            y.record.name
            for y in available.values()
            if x.costs != y.costs
            and all(m <= n for m, n in zip(y.costs, x.costs, strict=True))
        ]
    return {
        "different_bodies": len(batches),
        "vetoed": blocked,
        "aliases": [
            [r.record.name for r in group]
            for group in batches.values()
            if len(group) > 1
        ],
        "dominated_by": weak,
        "frontier": [k for k, v in weak.items() if not v],
        "speed_ranking": None,
        "performance_labels": 0,
        "device_access": False,
    }
