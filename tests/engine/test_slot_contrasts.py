"""Independent gates for matched J8 emulator counts. No timing claims."""

from dataclasses import replace

import pytest

from ironmule import tile_contrast as matched
from ironmule.tile_tradeoff import Arm


def fixture():
    # Deliberately small counts. A structural vote never implies a gain.
    a = Arm(
        "control", 8, "direct", "0" * 64, 98, 20768, 4240, 0, 8, 16, 0, 0, 101, 83, ()
    )
    return matched.Schedule(a, 688, 0, ((0, 0),) * 8, 20768)


def test_same_shape_requires_both_reductions_and_protects_residency_and_banks():
    base = fixture()
    row = replace(
        base.record,
        name="trial",
        physical="1" * 64,
        regs=101,
        main_sites=100,
        stress_sites=82,
    )
    outcome = matched.compare(base, replace(base, record=row, sites=1104), base)
    assert outcome["fewer_instructions_and_checks_passed"]
    assert outcome["risk"] == ["registers", "sites"] and not outcome["gpu_evidence"]
    for reason, change in (
        ("main", {"main_sites": 101}),
        ("stress", {"stress_sites": 83}),
        ("ceiling", {"regs": 129}),
        ("waves", {"shared_issues": 4241}),
        ("extra_bank_rounds", {"pressure": 1}),
        ("same_body", {"physical": "0" * 64}),
        ("local_access", {"veto": ("local_access",)}),
    ):
        bad = replace(base, record=replace(row, **change))
        checked = matched.compare(base, bad, base)
        assert (
            reason in checked["vetoes"]
            and not checked["fewer_instructions_and_checks_passed"]
        )
    with pytest.raises(ValueError):
        matched.compare(base, replace(base, record=replace(row, allocated=41504)), base)
    with pytest.raises(ValueError):
        matched.compare(base, replace(base, extra_words=4096), base)


def test_prior_red_counts_remain_red_until_excess_reads_are_removed():
    base = fixture()
    old = replace(
        base, record=replace(base.record, veto=("payload_words",)), extra_words=4096
    )
    trial = replace(
        old,
        record=replace(old.record, physical="1" * 64, main_sites=90, stress_sites=75),
    )
    checked = matched.compare(old, trial, base)
    assert checked["lower_both"] and checked["vetoes"] == ["payload_words"]
    revised = replace(trial, record=replace(trial.record, veto=()), extra_words=0)
    ok = matched.compare(old, revised, base)
    assert ok["fewer_instructions_and_checks_passed"] and ok["parent_vetoes"] == [
        "payload_words"
    ]
    assert not ok["gpu_evidence"] and not ok["vetoes"]


def test_duplicate_bodies_do_not_gain_votes_or_hide_disagreement():
    base = fixture()
    child = replace(base, record=replace(base.record, name="alias"))
    summary = matched.frontier((base, child))
    assert summary["aliases"] == [["control", "alias"]]
    assert summary["different_bodies"] == 1 and summary["frontier"] == ["control"]
    assert summary["speed_ranking"] is None and not summary["device_access"]
    with pytest.raises(ValueError):
        matched.frontier((base, replace(child, sites=696)))
    with pytest.raises(ValueError):
        matched.frontier((base, base))


def test_equal_total_staging_is_insufficient_when_one_window_is_lost():
    original = fixture()
    a = replace(
        original.record, mode="merged", fences=8, opportunities=7, allocated=41504
    )
    base = replace(
        original, record=a, windows=((0, 0),) + ((8, 64),) * 7, live_bytes=41504
    )
    b = replace(a, name="trial", physical="b" * 64, main_sites=80, stress_sites=80)
    child = replace(base, record=b, windows=((0, 0), (7, 64), (9, 64)) + ((8, 64),) * 5)
    result = matched.compare(base, child, original)
    assert result["delta"]["window_dot"] == 0 and result["vetoes"] == ["window_loss"]


def test_seven_issues_cannot_hide_four_late_commits_or_train_a_win():
    original = fixture()
    old = replace(original.record, mode="ahead", opportunities=7, allocated=41504)
    base = replace(original, record=old, live_bytes=41504)
    new = replace(old, name="late", physical="c" * 64, main_sites=60, stress_sites=57)
    with pytest.raises(ValueError, match="unreported lead"):
        replace(base, record=new, missed_commits=4)
    bad = replace(new, veto=("overlap-order",))
    with pytest.raises(ValueError, match="unreported lead"):
        replace(base, record=bad)
    child = replace(base, record=bad, missed_commits=4)
    result = matched.compare(base, child, original)
    assert result["lower_both"] and not result["fewer_instructions_and_checks_passed"]
    assert (
        result["delta"]["issued_before_read"] == 0
        and result["delta"]["overlap_candidates"] == -4
    )
    assert matched.frontier((base, child))["vetoed"] == {"late": ["overlap-order"]}
