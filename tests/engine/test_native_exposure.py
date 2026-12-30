"""Fixed-path ceilings never credit a late operation to an earlier delivery."""

import itertools
from dataclasses import replace
from statistics import median

import pytest

from ironmule import native_exposure as site


def _wave():
    return site.Wave(
        201,
        (76, 30, 31),
        (182, 185, 183),
        (
            site.Region(4, 22, (1, 2), 13, (("a", 9),)),
            site.Region(42, 72, (0,), 27, (("b", 21), ("a", 3))),
        ),
    )


def test_slots_get_only_the_work_that_preceded_their_delivery():
    x = _wave()
    assert x.opportunity("a") == (12, (12, 9, 9))
    assert x.opportunity("b") == (21, (21, 0, 0))
    res = site.conditional((x,), "b")
    assert res["observed_ns"] == 21 and res["share"] == 21 / 201
    assert res["throughput_ratio_if_removed"] == 201 / 180
    assert res["throughput_ratio_if_doubled"] == 402 / 381
    assert res["delivery"]["first"]["no_exposure"] == 2
    assert res["delivery"]["first"]["fraction_reduction"]["removed"]["median"] == 0
    assert (
        res["delivery"]["finish"]["projected_quarter_ns"]["double_speed"]["p95"] == 698
    )
    assert res["measured_speedup"] is None and not res["can_promote"]


def test_percentiles_are_reordered_after_projection_and_ineligible_calls_stay():
    # The formerly slowest request crosses the p95 boundary in both projections.
    items = [(t, 0) for t in range(60, 79)] + [(100, 60)]
    waves = tuple(
        site.Wave(
            131,
            (time,),
            (128,),
            (site.Region(1, time - 2, (0,), time - 4, (("live", x),) if x else ()),),
        )
        for time, x in items
    )
    result = site.conditional(waves, "live")
    assert result["exposed_waves"] == 1 and result["wall_ns"] == 2620
    observed = result["delivery"]["first"]["observed_quarter_ns"]
    assert observed["p95"] == 312 and observed["max"] == 400
    for units, kind in enumerate(("double_speed", "removed"), 1):
        times = sorted(4 * t - 2 * units * x for t, x in items)
        target = result["delivery"]["first"]["projected_quarter_ns"][kind]
        assert target == {"median": median(times), "p95": 308, "max": 312}
    assert site.conditional(waves, "absent")["rank"] is None
    assert site.rank(waves[:-1])["candidate"] is None


def test_full_slot_map_required_and_ledger_cannot_charge_unknown_or_wait():
    x = _wave()
    a, b = x.windows
    for changes in (
        {"slots": (1, 1)},
        {"slots": (True,)},
        {"work": (("a", 7), ("a", 1))},
        {"work": (("barriers", 1),)},
        {"work": (("uncovered", 2),)},
        {"work": (("a", 14),)},
    ):
        with pytest.raises(ValueError):
            replace(a, **changes)
    for change in (
        {"windows": (a,)},
        {"windows": (a, replace(b, slots=(2,)))},
        {"windows": (a, replace(b, start=30))},
        {"first": (65, 30, 31)},
        {"finish": (70, 80, 81)},
    ):
        with pytest.raises(ValueError):
            replace(x, **change)


def test_ranking_is_independent_of_ingestion_order_and_has_explicit_tie_break():
    x = _wave()
    a, b = x.windows
    tie = replace(x, windows=(a, replace(b, work=(("b", 12), ("a", 3)))))
    for series in itertools.permutations([x, tie]):
        result = site.rank(series)
        assert result["order"] == ["b", "a"] and result["nonwork_or_unknown_ns"] == 23
    assert site.rank((tie,))["candidate"] == "a"
