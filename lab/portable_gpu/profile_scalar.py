"""Supplemental mixed-wave execution evidence, independent of the HTTP performance verdict."""

from __future__ import annotations

from ironmule import moe_codegen
from ironmule._experience_store import encode

FIELD = "scalar_mmvq"


def reading(state, plan):
    """The device counts actual striped launches by column, never graph submissions."""
    prefill = state["prefill"]
    if not moe_codegen.scalar_plan(plan):
        if prefill is not None and FIELD in prefill:
            raise ValueError("unassigned scalar MMVQ counter")
        return None
    if type(prefill) is not dict or type(prefill.get(FIELD)) is not dict:
        raise ValueError("missing scalar MMVQ counter")
    row = prefill[FIELD]
    values = row.get("calls")
    if (
        type(values) is not list
        or len(values) != 9
        or any(type(n) is not int or not 0 <= n < 2**63 for n in values)
        or any(values[:2])
        or encode(row) != encode({"rows": plan["rows"], "stripe": 8, "calls": values})
    ):
        raise ValueError("invalid scalar MMVQ snapshot")
    return tuple(values)


def delta(previous, current, plan, *, width=None):
    before, after = reading(previous, plan), reading(current, plan)
    if after is None:
        return None
    counts = [b - a for a, b in zip(before, after, strict=True)]
    if min(counts) < 0:
        raise ValueError("decreasing scalar MMVQ counter")
    if width is not None and (
        width not in (2, 16) or any(counts[width + 1 :]) or not any(counts)
    ):
        raise ValueError("missing or misplaced scalar MMVQ execution")
    return counts


def audit(archive):
    """Require each mixed wave in both orders to contribute its own launches.

    The first 16 requests may split into smaller batches. No individual
    kernel here is a 16-column kernel. Count the whole measured wave,
    without assigning its time or all of its calls to decode.
    """
    from . import paired_watch

    scope = archive["scope"]
    plan = scope.get("strategy")
    reports = []
    for period, order in zip(archive["rounds"], paired_watch.ORDERS, strict=True):
        if tuple(arm["name"] for arm in period["arms"]) != order:
            raise ValueError("wrong scalar MMVQ controls")
        for arm in period["arms"]:
            selected = plan if arm["name"] == "B" else None
            previous = arm["before"]
            reading(previous, selected)
            waves = arm["result"]
            for wave in waves["copy_waves"]:
                current = wave["worker"]
                delta(previous, current, selected)
                previous = current
            observation = []
            for wave, width in zip(waves["quality_waves"], (16, 2), strict=True):
                if len(wave["requests"]) != width:
                    raise ValueError("unexpected scalar MMVQ wave")
                current = wave["worker"]
                observation.append(delta(previous, current, selected, width=width))
                previous = current
            if reading(arm["after"], selected) != reading(previous, selected):
                raise ValueError("unmatched final scalar MMVQ counter")
            if moe_codegen.scalar_plan(selected):
                reports.append(observation)
    return reports
