"""Conservative diagnosis for paired prefill experiments, without service authority.

Each panel replays the same requests under two loads. All comparisons
within it describe one unit of evidence. A direction is a reason to run a
different counterexperiment, never a confidence interval or a speed record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ARMS = "ABCLSX"


@dataclass(frozen=True)
class PromptBlock:
    panel: int
    lead: int
    first: Mapping[str, int]
    end: Mapping[str, int]
    short: Mapping[str, int]
    long: Mapping[str, int]

    def validate(self):
        if (
            type(self.panel) is not int
            or self.panel < 0
            or type(self.lead) is not int
            or self.lead not in (7, 16)
        ):
            raise ValueError("unrecognized prompt panel or arrival")
        for table in (self.first, self.end, self.short, self.long):
            if set(table) != set(ARMS) or not all(
                type(v) is int and v > 0 for v in table.values()
            ):
                raise ValueError("requires complete positive nanosecond observations")
        for k in ARMS:
            if not self.short[k] + self.long[k] <= self.first[k] <= self.end[k]:
                raise ValueError("overlapping or reversed prompt timing")


def _differences(values):
    """Integer contrasts at twice the measured scale for half-ns stock means."""
    center = values["A"] + values["X"]
    gap = 2 * abs(values["A"] - values["X"])
    return {
        "segment": (2 * values["B"] - center, gap),
        "reuse_given_split": (2 * (values["C"] - values["B"]), gap),
        "all": (2 * values["C"] - center, gap),
        "short_only": (2 * values["S"] - center, gap),
        "long_only": (2 * values["L"] - center, gap),
        "short_given_long": (2 * (values["C"] - values["L"]), gap),
        "long_given_short": (2 * (values["C"] - values["S"]), gap),
        "interaction": (
            2 * (values["C"] - values["S"] - values["L"]) + center,
            2 * gap,
        ),
    }


def _label(votes):
    if all(v < 0 for v in votes):
        return "consistently_lower"
    if all(v > 0 for v in votes):
        return "consistently_higher"
    if min(votes) < 0 < max(votes):
        return "reversal"
    return "unresolved"


def diagnose(blocks: Sequence[PromptBlock]):
    """Summarize signs only when they exceed stock drift at every load."""
    panels = set()
    seen = set()
    for block in blocks:
        block.validate()
        panels.add(block.panel)
        seen.add((block.panel, block.lead))
    if len(panels) < 2 or len(seen) != len(blocks) or len(seen) != 2 * len(panels):
        raise ValueError("need unique complete paired-load panels")
    ordered = sorted(blocks, key=lambda b: (b.panel, b.lead))
    channels = {}
    for metric in ("short", "long", "first", "end"):
        cells = [_differences(getattr(b, metric)) for b in ordered]
        out = {}
        for contrast in cells[0]:
            votes = [
                int(d > gap) - int(d < -gap) for d, gap in (c[contrast] for c in cells)
            ]
            out[contrast] = {"direction": _label(votes), "votes": votes}
        channels[metric] = out

    # A shorter prompt operation may coincide with later completion.
    # Require the isolated AND the conditional contrasts for a width.
    requests = []
    for metric, other in (("short", "long"), ("long", "short")):
        by_channel = channels[metric]
        standalone = metric + "_only"
        conditional = metric + "_given_" + other
        fast = all(
            by_channel[k]["direction"] == "consistently_lower"
            for k in (standalone, conditional)
        )
        split = by_channel["segment"]["direction"]
        reuse = by_channel["reuse_given_split"]["direction"]
        if fast:
            reason = "check_downstream_cost"
            if all(
                channels[k][op]["direction"] == "consistently_lower"
                for k in ("first", "end")
                for op in (standalone, conditional)
            ):
                reason = "check_fresh_workload"
        elif split == "consistently_higher" and reuse == "consistently_lower":
            reason = "isolate_split_overhead"
        elif reuse == "consistently_higher":
            reason = "separate_deferred_copy_from_suffix"
        else:
            reason = "profile_unchanged_prefill"
        requests.append([metric, reason])
    return {
        "panel_count": len(panels),
        "order": [[b.panel, b.lead] for b in ordered],
        "contrasts": channels,
        "next_questions": requests,
        "automatic_adoption": False,
        "repeat": False,
        "gpu_transfer": False,
    }
