"""A failure streak, noisy clock, foreign board or proxy is no hardware limit."""

from dataclasses import replace

import pytest

from ironmule import performance_limits as limits
from ironmule import resource_roofline as roof
from ironmule._experience_store import encode, sha


def key(x):
    return sha(encode(x))


CTX = limits.Context(*map(key, ("card", "service", "algorithm", "protocol")))
CLOCKS = {"now_ns": 2000, "max_age_ns": 1000}


def change(i, reduced, other=None):
    return limits.Contrast(
        CTX,
        key(i),
        key(("trace", i)),
        i,
        ((1000, reduced, 1000), (1100, other or reduced, 1000)),
        0,
        True,
    )


def test_all_outcomes_against_the_current_menu_without_a_hardware_maximum():
    trials = tuple(change(i, 1000 + i) for i in range(1, 151))
    menu = tuple(r.candidate for r in trials)
    for choices, state in [
        (menu, "search_exhausted"),
        (menu + (key("novel"),), "insufficient_evidence"),
        ((), "insufficient_evidence"),
    ]:
        result = limits.classify(CTX, proposed=choices, contrasts=trials, **CLOCKS)
        assert (
            not result["hardware_maximum"]
            and result["state"] == state
            and not result["permission"]
        )
    assert (
        limits.classify(CTX, contrasts=(change(1, 800, 1020),), **CLOCKS)["state"]
        == "insufficient_evidence"
    )
    assert (
        limits.classify(CTX, contrasts=(change(1, 800),), **CLOCKS)["state"]
        == "large_observed_opportunity"
    )
    gain = (change(1, 950), change(2, 980), change(3, 995))
    assert (
        limits.classify(CTX, contrasts=gain, **CLOCKS)["state"] == "diminishing_returns"
    )
    assert not limits.classify(
        CTX, contrasts=(*gain[:2], replace(gain[-1], error_ns=9)), **CLOCKS
    )["diminishing"]
    assert not limits.classify(
        CTX, contrasts=(replace(change(1, 400), valid=False),), **CLOCKS
    )["opportunity"]
    with pytest.raises(ValueError):
        limits.classify(CTX, contrasts=trials + trials, **CLOCKS)


def evidence():
    work = roof.Demand(
        CTX.scope, CTX.algorithm, "lower_bound", "fp32", 960, 480, 0, 0, 25, 2
    )
    specs = tuple(
        roof.Rate(
            CTX.device, k, work.unit(k), "nominal", 1_000_000_000, key(("nominal", k))
        )
        for k in ("compute", "dram")
    )
    calibration = tuple(
        roof.Sample(
            key(("calibrate", k, i)),
            CTX.device,
            CTX.protocol,
            k,
            work.unit(k),
            980 + i,
            1000,
            1200 + i,
        )
        for k in ("compute", "dram")
        for i in range(3)
    )
    repeats = tuple(
        limits.Repeat(
            CTX, key(("repeat", i)), 1300 + i, 1000, 3, replace(work, basis="counter")
        )
        for i in range(3)
    )
    return dict(
        floor=work, nominal=specs, calibration=calibration, repeats=repeats, **CLOCKS
    )


def test_proximity_depends_on_clock_error_assumptions_and_independent_rates():
    ev = evidence()

    def check(**kw):
        return limits.classify(CTX, **(ev | kw))

    report = check()
    assert (
        report["state"] == "near_conditional_limit"
        and report["consider_new_algorithm"]
        and not report["hardware_maximum"]
    )
    assert all(r["near"] for r in report["evidence"])
    measured = report["evidence"][0]["measured"]["lines"]["measured"]
    assert measured["practical_efficiency"] == pytest.approx(960 / 981)
    assert measured["limiting"] == ["compute"]
    for kw in [
        {"calibration": ()},
        {"calibration": ev["calibration"][:-1]},
        {"nominal": ev["nominal"][:1]},
        {"floor": None},
        {"floor": replace(ev["floor"], dram=None)},
        {"repeats": ev["repeats"][:2]},
        {"repeats": tuple(replace(r, uncertainty_ns=100) for r in ev["repeats"])},
        {"floor": replace(ev["floor"], compute=300)},
    ]:
        assert check(**kw)["state"] == "insufficient_evidence"
    for kw in [
        {"floor": replace(ev["floor"], basis="conditional")},
        {"floor": replace(ev["floor"], compute=961)},
        {"floor": replace(ev["floor"], algorithm=key("less work"))},
        {"max_age_ns": 300},
        {"now_ns": 1000},
        {"repeats": ev["repeats"] * 2},
        {
            "calibration": tuple(
                replace(r, device=key("foreign")) for r in ev["calibration"]
            )
        },
        {
            "calibration": (
                replace(ev["calibration"][0], run=ev["repeats"][0].run),
                *ev["calibration"][1:],
            )
        },
    ]:
        with pytest.raises(ValueError):
            check(**kw)


def test_algorithm_change_requires_new_counter_data_and_can_move_the_estimated_floor():
    before = evidence()
    new = replace(CTX, algorithm=key("reduced arithmetic"))
    with pytest.raises(ValueError):
        limits.classify(new, **before)
    after = replace(before["floor"], algorithm=new.algorithm, compute=240)
    first, last = [
        roof.assess(w, before["nominal"], device=CTX.device)
        for w in (before["floor"], after)
    ]
    shift = roof.compare(first, last, kind="nominal")
    assert shift["before"] == ["compute"] and shift["after"] == ["dram"]
    assert shift["conditional_speedup"] == 2 and shift["measured_gain"] is None
