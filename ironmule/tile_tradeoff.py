"""Turn matched compiler ablations into falsifiable lab questions.

Counts for different widths or workloads are never pooled. A larger
operand issue count is a reason for a control, never a latency estimate.
This module can neither compile a proposal nor authorize a device.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import matrix_experiment


def _check(condition, msg):
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True)
class Arm:
    name: str
    width: int
    mode: str
    physical: str
    regs: int
    allocated: int
    shared_issues: int
    pressure: int
    waits: int
    fences: int
    opportunities: int
    header_late: int
    main_sites: int
    stress_sites: int
    veto: tuple[str, ...]

    def __post_init__(self):
        _check(self.width in (8, 16) and type(self.width) is int, "unexpected width")
        _check(
            type(self.name) is str
            and self.name
            and self.mode in ("direct", "reserve", "rotate", "ahead", "merged"),
            "bad path",
        )
        _check(
            type(self.physical) is str
            and len(self.physical) == 64
            and all(x in "0123456789abcdef" for x in self.physical),
            "bad body",
        )
        _check(
            type(self.veto) is tuple and all(type(x) is str and x for x in self.veto),
            "undocumented veto",
        )
        _check(
            all(
                type(z) is int and z > 0
                for z in (
                    self.shared_issues,
                    self.main_sites,
                    self.stress_sites,
                    self.waits,
                    self.fences,
                )
            ),
            "missing work",
        )
        _check(
            all(
                type(z) is int and z >= 0
                for z in (self.opportunities, self.header_late, self.pressure)
            )
            and self.header_late <= 8,
            "unknown timing",
        )
        _check(
            self.waits == 8
            and self.fences == (8 if self.mode == "merged" else 16)
            and self.opportunities == (7 if self.mode in ("ahead", "merged") else 0),
            "unexpected copy epochs",
        )
        _check(self.limit["modeled_block_limit"] > 0, "invalid residency")

    @property
    def limit(self):
        return matrix_experiment.sm86(self.regs, self.allocated)

    @property
    def blockers(self):
        return [*self.veto, *(["extra_bank_rounds"] if self.pressure else [])]

    def dimensions(self):
        return (
            self.main_sites,
            self.stress_sites,
            self.shared_issues,
            self.regs,
            self.allocated,
            self.header_late,
            self.fences,
            -self.opportunities,
            -self.limit["modeled_block_limit"],
        )


def dominates(left, right):
    _check(
        left.width == right.width and not (left.blockers or right.blockers),
        "unmatched pair",
    )
    a, b = left.dimensions(), right.dimensions()
    return a != b and all(x <= y for x, y in zip(a, b, strict=True))


def _projection(x):
    cap = x.limit
    target = cap["next_registers"]
    return {
        "resident_ceiling": cap["modeled_block_limit"],
        "register_target": target,
        "register_cut": None if target is None else x.regs - target,
        "requires_other_change": target is None,
    }


def _comparison(a, b):
    _check(
        a.mode == "direct" and b.mode == "merged" and a.width == b.width,
        "different populations",
    )
    return {
        "reference": a.name,
        "staged": b.name,
        "vetoed": bool(a.blockers or b.blockers),
        "original_sites": [a.main_sites, b.main_sites],
        "stress_sites": [a.stress_sites, b.stress_sites],
        "more_work_in_both": b.main_sites > a.main_sites
        and b.stress_sites > a.stress_sites,
        "header_deferred": b.header_late > a.header_late,
        "reuse_windows": b.opportunities,
        "benefit_observed": None,
    }


def study(groups):
    """Use one control and one merged comparison per layout at each width.

    Only compare complete cohorts. Keep observations on rejected paths.
    Dominance is relative to this structural vector and never constitutes
    a measured speed ranking. A missing control never makes a proposal win.
    """
    _check(type(groups) is dict and groups, "missing experiment")
    all_names = set()
    designs = {}
    for width, pairs in sorted(groups.items()):
        _check(
            type(pairs) is dict and set(pairs) == {"xor", "linear"}, "missing layout"
        )
        selected = []
        contrasts = []
        identifiers = set()
        for key in ("linear", "xor"):
            arms = pairs[key]
            _check(
                type(arms) is tuple
                and all(type(x) is Arm and x.width == width for x in arms),
                "wrong width",
            )
            expected = (
                ("direct", "reserve", "rotate", "ahead", "merged")
                if width == 8
                else ("direct", "merged")
            )
            _check(tuple(x.mode for x in arms) == expected, "missing ablation")
            for x in arms:
                _check(x.name not in all_names, "duplicate observation")
                all_names.add(x.name)
                identity = (x.physical, x.allocated)
                _check(identity not in identifiers, "duplicate configuration")
                identifiers.add(identity)
            selected.extend(arms)
            contrasts.append(_comparison(arms[0], arms[-1]))
        available = [x for x in selected if not x.blockers]
        excluded = {x.name: x.blockers for x in selected if x.blockers}
        dominated = {
            x.name: [y.name for y in available if dominates(y, x)] for x in available
        }
        frontier = [k for k, v in dominated.items() if not v]
        limit = {x.name: _projection(x) for x in available}
        contested = [x for x in contrasts if not x["vetoed"]]
        reason = "insufficient_controls"
        if len(contested) == len(pairs):
            if all(
                x.limit["modeled_block_limit"] == 1
                and x.limit["next_registers"] is not None
                for x in available
            ):
                reason = "test_shorter_fragment_lifetimes_and_check_spills"
            elif all(x["more_work_in_both"] for x in contested):
                reason = "test_constant_slot_two_step_schedule_with_symmetric_control"
            else:
                reason = "requires_independent_timing"
        designs[str(width)] = {
            "bodies": len({x.physical for x in selected}),
            "configurations": len(selected),
            "excluded": excluded,
            "structural_frontier": frontier,
            "dominated_by": dominated,
            "projection": limit,
            "paired_counts": contrasts,
            "question": reason,
            "device_answer": None,
        }
    return {
        "per_width": designs,
        "timing_actions": 0,
        "device_qualified": False,
        "training_labels": 0,
        "pause": True,
        "serving_choice": None,
        "performance_prediction": None,
    }
