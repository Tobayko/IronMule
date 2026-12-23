"""Rank a physical slot move from past G1 output lengths. Offline CPU experiments only."""
from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise, permutations, product

from ironmule._experience_store import sha

from . import (
    generation_bundle,
    paired_35b,
    paired_watch,
    profile_front,
    profile_overlap,
)


def require(ok, label):
    if not ok:
        raise ValueError(f"unverified cold slot experiment ({label})")


def controls(archive):
    """Only the first study's two G1 controls in both orders can supply training samples."""
    name, pin = profile_overlap.HISTORY[0]
    summary = generation_bundle._read(profile_overlap.RESULTS / f"rtx-a6000-{name}-35b-20261222.json", 1 << 20)
    require(sha(summary) == pin, "summary")
    service = json.loads(summary, object_pairs_hook=paired_watch._unique_pairs)
    raw = generation_bundle._read(archive, 8 << 20)
    # Pinned transfer, current unmodified Watcher and both controls. No
    # later proposal, answer text or timing goes into the learner.
    profile_front._match(raw, service)
    require([t["status"] for t in service["trials"][:2]] == ["passed", "veto"], "parent")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = sorted(n for n in z.namelist() if n.endswith("/archive.json"))
        trial = json.loads(z.read(names[1]), object_pairs_hook=paired_watch._unique_pairs)
    records = []
    for period, seed, order in zip(trial["rounds"], paired_35b.SEEDS, paired_watch.ORDERS, strict=True):
        require(period["seed"] == seed, "workload")
        rows = []
        for arm, expected in zip(period["arms"], order, strict=True):
            require(arm["name"] == expected, "arm order")
            if expected != "B":
                requests = arm["result"]["quality_waves"][0]["requests"]
                rows.append(tuple((r["prompt_tokens"], r["completion_tokens"]) for r in requests))
        require(len(rows) == 2 and rows[0] == rows[1], "inconsistent G1 answers")
        records.append(rows[0])
    return sha(raw), tuple(records)


@dataclass(frozen=True)
class Placement:
    length: int
    right: bool
    shapes: tuple[tuple[int, ...], ...]

    def assign(self, lengths):
        """Map sorted queue positions to physical slots without changing the queue."""
        require(tuple(lengths) in self.shapes and all(type(n) is int for n in lengths), "unknown wave")
        selected = [i for i, n in enumerate(lengths) if n == self.length]
        rest = [i for i, n in enumerate(lengths) if n != self.length]
        physical = rest + selected if self.right else selected + rest
        return tuple(physical.index(i) for i in range(len(lengths)))


def _gain(bins, length, right):
    """Exact mean and worst reduction in groups over all ties, without factorial expansion.

    After token k, each adjacent pair still alive saves one group. Across the
    remaining decode steps that contributes min(outputs_left, outputs_right)-1.
    A move keeps the interior of every bin unchanged. Only the endpoints of
    bins touching a changed boundary are needed. Draw distinct *positions*,
    retaining their multiplicities when the output lengths agree.
    """
    before = sorted(bins)
    after = [n for n in before if n != length]
    after.insert(len(after) if right else 0, length)
    old, new = set(pairwise(before)), set(pairwise(after))
    edges = [(i, j, 1 if (i, j) in new else -1) for i, j in sorted(new ^ old)]
    if not edges:
        return 0, Fraction()
    relevant = sorted({n for i, j, _ in edges for n in (i, j)})
    endpoints = []
    for key in relevant:
        values = bins[key]
        both = any(i == key for i, _, _ in edges) and any(j == key for _, j, _ in edges)
        if both and len(values) > 1:
            endpoints.append(tuple(permutations(values, 2)))
        else:
            endpoints.append(tuple((v, v) for v in values))
    # For one edge move at most four bins change neighbours.
    total = count = 0
    worst = None
    for assignment in product(*endpoints):
        bounds = dict(zip(relevant, assignment, strict=True))
        delta = sum(sign * (min(bounds[i][1], bounds[j][0]) - 1) for i, j, sign in edges)
        total += delta
        count += 1
        worst = delta if worst is None else min(worst, delta)
    return worst, Fraction(total, count)


def learn(records):
    """One move for both training shapes. No worse tie order allowed for either."""
    require(len(records) == 2, "both control periods required")
    shapes = []
    samples = []
    for row in records:
        require(len(row) == 16, "only complete first waves")
        bins = defaultdict(list)
        for n, k in row:
            require(type(n) is type(k) is int and 2 <= n <= 64 and 1 <= k <= paired_35b.MAX_TOKENS, "sample")
            bins[n].append(k)
        shapes.append(tuple(sorted(n for n, _ in row)))
        samples.append(bins)
    choices = []
    for length in sorted(set(samples[0]) & set(samples[1])):
        for right in (False, True):
            scores = [_gain(bins, length, right) for bins in samples]
            if all(worst >= 0 and mean > 0 for worst, mean in scores):
                choices.append((sum(mean for _, mean in scores), length, right))
    if not choices:
        return None
    _, length, right = max(choices)
    return Placement(length, right, tuple(shapes))
