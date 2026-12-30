"""Prevent duplicate pilots, mixed widths and arithmetic-only promotions."""

from dataclasses import replace
from hashlib import sha256

import pytest

from ironmule import tile_tradeoff as policy
from lab.portable_gpu import dream_pipeline447_finish as finish
from lab.portable_gpu import dream_pipeline448_study as ablations


def arm(label, mode, width=8, *, veto=()):
    if width == 16:
        label = "wide-" + label
    regs = 145 if width == 16 else 104
    allocation = 46080 if mode != "direct" else 23040
    staged = mode in ("merged", "ahead")
    body = label + "-" + ("direct" if mode == "reserve" else mode)
    return policy.Arm(
        label + "-" + mode,
        width,
        mode,
        sha256(body.encode()).hexdigest(),
        regs,
        allocation,
        529,
        0,
        8,
        8 if mode == "merged" else 16,
        7 if staged else 0,
        0,
        1200 if staged else 1000,
        113 if staged else 99,
        veto,
    )


def panel(width):
    states = (
        ("direct", "reserve", "rotate", "ahead", "merged")
        if width == 8
        else ("direct", "merged")
    )
    return {
        name: tuple(
            arm(name, state, width, veto=("reload",) if state == "rotate" else ())
            for state in states
        )
        for name in ("linear", "xor")
    }


def test_occupancy_limit_is_a_count_question_only():
    result = policy.study({8: panel(8), 16: panel(16)})
    narrow, wide = (result["per_width"][k] for k in ("8", "16"))
    assert wide["projection"]["wide-xor-merged"] == {
        "register_cut": 17,
        "register_target": 128,
        "resident_ceiling": 1,
        "requires_other_change": False,
    }
    assert narrow["projection"]["xor-merged"]["register_cut"] is None
    assert narrow["projection"]["linear-direct"]["register_target"] == 80
    assert narrow["bodies"] == 8 and narrow["configurations"] == 10
    assert "linear-rotate" in narrow["excluded"]
    assert "linear-reserve" not in narrow["structural_frontier"]
    assert (
        result["pause"]
        and not result["device_qualified"]
        and result["serving_choice"] is None
    )
    assert result["performance_prediction"] is None and result["training_labels"] == 0


def test_false_duplicate_or_incomplete_panels_cannot_hide_regressions():
    groups = panel(8)
    base, reserve, *rest = groups["linear"]
    duplicate = replace(reserve, allocated=base.allocated)
    with pytest.raises(ValueError, match="duplicate configuration"):
        policy.study({8: {**groups, "linear": (base, duplicate, *rest)}})
    with pytest.raises(ValueError, match="missing ablation"):
        policy.study({8: {**groups, "xor": groups["xor"][:-1]}})
    with pytest.raises(ValueError, match="unmatched pair"):
        policy.dominates(base, panel(16)["linear"][0])
    with pytest.raises(ValueError, match="unmatched pair"):
        policy.dominates(rest[0], base)


def test_favorable_counts_never_override_a_veto_or_conflicting_stress():
    groups = panel(8)
    paths = groups["linear"]
    short = replace(paths[-1], main_sites=1, stress_sites=1, veto=("bad_stores",))

    def select(last):
        result = policy.study({8: {**groups, "linear": (*paths[:-1], last)}})
        return result["per_width"]["8"]

    assert select(short)["question"] == "insufficient_controls"
    assert short.name not in select(short)["structural_frontier"]
    conflicts = replace(short, main_sites=1201, veto=())
    assert select(conflicts)["question"] == "requires_independent_timing"
    assert (
        select(replace(short, veto=(), pressure=1))["question"]
        == "insufficient_controls"
    )
    with pytest.raises(ValueError, match="missing work"):
        replace(conflicts, main_sites=True)
    with pytest.raises(ValueError, match="unexpected copy epochs"):
        replace(conflicts, opportunities=8)


@pytest.mark.parametrize("width", [8, 16])
def test_ordered_store_masks_distinguish_uneven_width_and_padding(width):
    for n in range(width + 1):
        for j in range(width // 4):
            expected = [i for i in range(256) if (j // 2) * 8 + 2 * (i % 4) + j % 2 < n]
            value = finish.expected([0, n], j)
            assert value == (
                int(bool(expected)),
                len(expected),
                len({i // 32 for i in expected}),
            )
    with pytest.raises(ValueError, match="unmatched width"):
        ablations.delta({"width": width}, {"width": 24 - width})
