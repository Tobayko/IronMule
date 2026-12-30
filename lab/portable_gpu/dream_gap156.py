"""Partial identification of the observed matrix leader under missing serial work."""

import json
from collections import Counter, defaultdict
from io import BytesIO
from itertools import accumulate
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_cost119 as cost
from . import dream_coverage134 as cov
from .dream_match import need


def gaps(batch):
    start = 0
    holes = []
    for at, length, _ in batch["events"]:
        need(
            type(at) is type(length) is int and start <= at and length > 0,
            "overlap or invalid clock",
        )
        if at > start:
            holes.append(at - start)
        start = at + length
    end = batch["span_ns"]
    need(type(end) is int and start <= end, "event beyond marker")
    if end > start:
        holes.append(end - start)
    return holes


def sensitivity(matrix, holes):
    """For a tie, only the sum of the k largest distinct holes matters."""
    need(
        set(matrix) == {"q4", "q5", "q8_with_fixup"}
        and all(type(x) is int and x > 0 for x in matrix.values())
        and all(type(x) is int and x > 0 for x in holes),
        "unverified durations",
    )
    leader = max(matrix, key=matrix.get)
    tied = sorted(k for k in matrix if matrix[k] == matrix[leader])
    total = sum(holes)
    results = {}
    for name, value in matrix.items():
        if name == leader and len(tied) == 1:
            continue
        lead = matrix[leader] - value
        minimum = 0 if lead == 0 else None
        before = after = 0
        if lead:
            for i, budget in enumerate(accumulate(sorted(holes, reverse=True)), 1):
                if budget >= lead:
                    minimum = i
                    after = budget
                    break
                before = budget
            need(
                (minimum is not None and before < lead <= after)
                or (minimum is None and before == total < lead),
                "wrong coverage boundary",
            )
        results[name] = {
            "lead_ns": lead,
            "worst_lead_ns": lead - total,
            "minimum_gaps": minimum,
            "insufficient_ns": before if lead else None,
            "sufficient_ns": after if minimum is not None else None,
        }
    return {
        "leaders": tied,
        "recorded_ns": dict(matrix),
        "uncovered_ns": total,
        "gaps": len(holes),
        "largest_gap_ns": max(holes, default=0),
        "comparisons": results,
    }


def audit(raw, reference, previous):
    need(
        sha(raw) == cov.PROFILE == previous["profile"]
        and sha(reference) == previous["reference"],
        "foreign archive",
    )
    waves = cov.routes._reference(reference)["waves"]
    expected = {(r["label"], r["marker"]): r for r in previous["rows"]}
    by_width = defaultdict(list)
    by_seed = defaultdict(list)
    pairs = []
    rows = []
    with ZipFile(BytesIO(raw)) as z:
        for label, ref in sorted(waves.items()):
            data = json.loads(z.read(label + ".json"))
            for ordinal, (shape, b) in enumerate(
                zip(cov.trace.calls(ref), data["batches"], strict=True)
            ):
                if shape["decode"]:
                    continue
                need(all(b[k] == v for k, v in shape.items()), "marker shape")
                prior = expected.pop((label, ordinal))
                clocks = cost.account(b, data["symbols"])["clocks"]
                holes = gaps(b)
                matrix = {
                    "q4": clocks["q4"],
                    "q5": clocks["q5"],
                    "q8_with_fixup": clocks["dense"] + clocks["fixup"],
                }
                need(
                    clocks["uncovered"] == sum(holes)
                    and b["span_ns"] == prior["span_ns"]
                    and b["prompt"] == prior["width"]
                    and matrix["q8_with_fixup"]
                    == sum(
                        t["matrix_ns"] + t["fix_ns"] for t in prior["times"].values()
                    ),
                    "time conservation",
                )
                row = {
                    "label": label,
                    "marker": ordinal,
                    "width": b["prompt"],
                    **sensitivity(matrix, holes),
                }
                rows.append(row)
                by_width[str(b["prompt"])].append((matrix, holes))
                if b["prompt"] == 110:
                    pairs.append(row)
                    by_seed[label.split("-")[0]].append((matrix, holes))

    def combine(group):
        counts = Counter()
        holes = []
        for m, g in group:
            counts.update(m)
            holes.extend(g)
        return sensitivity(counts, holes)

    need(
        not expected
        and len(rows) == len(previous["rows"]) == 76
        and len(pairs) == 12
        and sorted(map(len, by_seed.values())) == [6, 6],
        "unbalanced comparisons",
    )
    return {
        "profile": cov.PROFILE,
        "rows": rows,
        "widths": {k: combine(v) for k, v in by_width.items()},
        "pair_seeds": {k: combine(v) for k, v in by_seed.items()},
        "serial_missing_only": True,
        "event_loss_excluded": False,
        "gain": None,
        "next": "pause",
    }
