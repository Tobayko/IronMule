"""Critical work, rival branches, finite exploration and protected budgets."""

from dataclasses import replace

import pytest
from test_performance_limits import CTX, change, evidence, key

from ironmule import critical_path as cp
from ironmule import performance_plan as plan

COST = plan.Resources(10, 20, 0, 0)
BUDGET = plan.Resources(100, 50, 0, None)
TRACE = cp.Timeline(
    100,
    (
        cp.Step("load", cp.Span("weights", "transfer", 0, 10)),
        cp.Step("host", cp.Span("dispatch", "cpu", 10, 70), ("load",)),
        cp.Step("matrix", cp.Span("q4", "gpu", 10, 90), ("load",)),
        cp.Step("end", cp.Span("sync", "wait", 90, 100), ("matrix", "host")),
    ),
)
GPU = plan.Arm(key(1), "q4", "cuda", COST, experiment=change(1, 500))
CPU = plan.Arm(key(2), "dispatch", "cpp", COST, experiment=change(2, 100))


def choose(arms, observed=(), *, trace=TRACE, **kw):
    return plan.prioritize(
        CTX, trace, arms, observed, BUDGET, remaining=kw.pop("remaining", 1), **kw
    )


def test_recomputes_actual_join_and_avoids_surplus_work():
    action = choose((CPU, GPU))
    first, second = action["menu"]
    assert action["next"] == GPU.source and first["potential"] == 0 and first["blocked"]
    assert second["estimated_end_to_end_saving"] == pytest.approx(0.2)
    assert second["calibration"]["probability"] == 0.5 and not action["permission"]
    assert not choose((replace(GPU, overhead_ns=21),))["next"]
    risk = plan.Record(
        CTX, key(12), key("trial"), GPU.tactic, GPU.family, False, 0.2, -0.15
    )
    changed = choose((GPU,), (risk,))["menu"][0]
    assert (
        changed["calibration"]["probability"] < 0.5
        and changed["estimated_end_to_end_saving"] < 0.2
    )
    assert (
        choose((GPU,), (replace(risk, source=GPU.source),))["pause"] == "menu_exhausted"
    )
    with pytest.raises(ValueError):
        choose((CPU, CPU))
    with pytest.raises(ValueError):
        choose((GPU,), (risk, risk))
    with pytest.raises(ValueError):
        choose((GPU,), (replace(risk, context=replace(CTX, device=key("switch"))),))


def test_no_gpu_when_uncertain_no_time_or_new_information():
    for prices in (
        plan.Resources(0, 20, 1, None),
        plan.Resources(0, 20, 1, 1),
        plan.Resources(0, 20, 1, 0),
        plan.Resources(101, 20, 0, 0),
    ):
        result = choose((replace(GPU, resources=prices),))
        assert (
            not result["next"]
            and result["menu"][0]["blocked"] == "price_unknown_or_exceeds_budget"
        )
    assert choose((GPU,), remaining=0)["pause"] == "trial_limit"
    assert choose((GPU,), plateau=True)["pause"] == "no_supported_experiment"
    assert choose(())["pause"] == "menu_exhausted"
    shorter = replace(
        GPU,
        source=key(3),
        resources=plan.Resources(5, 1, 0, 0),
        experiment=change(3, 500),
    )
    assert choose((GPU, shorter))["next"] == shorter.source


def test_plateau_needs_an_actual_work_change_and_cannot_turn_marker_time_into_a_win():
    a = evidence()
    work = a["floor"]
    smaller = replace(work, algorithm=key(5), compute=200)
    arm = plan.Arm(
        smaller.algorithm,
        "q4",
        "algorithm",
        COST,
        experiment=change(5, 500),
        work=plan.WorkChange(work, smaller),
    )
    exposure = plan.Exposure(500, (("q4", 125),), key("marker"))
    x = choose((GPU, arm), trace=exposure, plateau=True, rates=a["nominal"])
    assert x["next"] == arm.source
    r = x["menu"][1]
    assert r["estimated_end_to_end_saving"] is None and r["conditional_saving"] == 0.125
    assert r["envelopes"]["nominal"]["conditional_speedup"] == 2
    assert choose((arm,), plateau=True, exploration_left=0)["next"] is None
    with pytest.raises(ValueError):
        replace(arm, work=plan.WorkChange(work, replace(smaller, compute=960)))
    with pytest.raises(ValueError):
        replace(arm, work=plan.WorkChange(work, replace(smaller, dram=None)))
    with pytest.raises(ValueError):
        replace(exposure, rows=(("q4", 400), ("cpu", 400)))
    history = tuple(
        plan.Record(
            CTX, key(("s", i)), key(("t", i)), "algorithm", "q4", False, 0.1, -0.01
        )
        for i in range(100)
    )
    assert (
        choose((replace(arm, experiment=None),), history, trace=exposure, plateau=True)[
            "menu"
        ][0]["blocked"]
        == "little_information"
    )
