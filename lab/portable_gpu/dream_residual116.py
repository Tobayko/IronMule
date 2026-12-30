"""Offline-only. Locate lost first-token time without assigning causes to waits."""

from . import dream_factor115_check as gate
from .dream_match import need


def partition(row):
    """Split the path to the later first token, counting concurrent workers once."""
    need(row["mode"] >= 2, "release receipts only")
    clocks = gate.measure(row)
    start = row["run"][0]
    left, right = row["window"]
    cursor = left
    gaps = []
    expert = 0
    for (a,), (b,) in row["ops"]:
        first, last = min(a[2], b[2]), max(a[3], b[3])
        gaps.append(first - cursor)
        expert += last - first
        cursor = last
    head, stop = row["head"][-2:]
    parts = {
        "launch": left - start,
        "before_expert": gaps[0],
        "expert": expert,
        "between_experts": sum(gaps[1:]),
        "until_head": head - cursor,
        "head": stop - head,
        "after_head": right - stop,
        "delivery": max(row["first"]) - right,
    }
    need(
        min(parts.values()) >= 0
        and sum(parts.values()) == clocks["first"]
        and parts["expert"] == clocks["expert"]
        and parts["head"] == clocks["head"],
        "time overlap",
    )
    return parts


def explain(rows, summary):
    need(len(rows) == 108 and len(summary["contrasts"]) == 12, "incomplete comparison")
    result = []
    for i, contrast in enumerate(summary["contrasts"]):
        wave = rows[i * 9 : (i + 1) * 9]
        seen = set()
        for j in (0, 3, 6):
            trio = wave[j : j + 3]
            if i % 2:
                trio[0], trio[1] = trio[1], trio[0]
            mask = trio[1]["mask"]
            need(
                mask in gate.ARMS
                and mask not in seen
                and all(r["case"] == contrast["case"] for r in trio)
                and trio[0]["mask"] == trio[2]["mask"] == "00",
                "mismatched assignment",
            )
            seen.add(mask)
            parts = [partition(r) for r in trio]
            first = contrast["arms"][mask]["ns"]["first"]
            need(
                [sum(p.values()) for p in parts] == first,
                "inconsistent first-token clocks",
            )
            current = parts[1]
            deltas = []
            for ctrl in (0, 2):
                change = {k: v - parts[ctrl][k] for k, v in current.items()}
                need(
                    sum(change.values()) == first[1] - first[ctrl],
                    "unreconciled remainder",
                )
                deltas.append(change)
            target = current["expert"] * int(mask[0]) + current["head"] * int(mask[1])
            gap = first[1] - min(first[0], first[2])
            result.append(
                {
                    "case": contrast["case"],
                    "direction": i % 2,
                    "mask": mask,
                    "first_ns": first,
                    "parts_ns": parts,
                    "deltas_ns": deltas,
                    "target_ns": target,
                    "gap_ns": gap,
                    "remaining_gap_if_free_ns": gap - target,
                    "insufficient_even_if_free": gap >= target,
                    "if_twice_as_fast": target / (2 * first[1]),
                }
            )
    return {
        "rows": result,
        "assumption": "all other spans held fixed",
        "scope": "observed first-token path only",
        "cause_confirmed": False,
        "service_transfer": None,
        "performance_evidence": False,
        "adopt": False,
    }
