"""Synthetic candidate rankings only. A direct probe cannot qualify a worker."""
from copy import deepcopy
from math import log

import pytest
from test_layout_generation import routes
from test_mixed_policy import _sample
from test_short_layout import _veto
from test_split_cuda_search import setup_split
from test_wave_policy import BINARY, PARENT

from ironmule import arrival_policy, evolution, layout_policy, ttft_policy


def _setup(*, legacy=False):
    champion, history = setup_split()
    runtime = champion["runtime"]
    runtime.update(stream_dispatch=arrival_policy.NATIVE_FIRST, prefill_rendezvous="first-long-v1")
    if not legacy:
        runtime["dual_dispatch"] = arrival_policy.DUAL
    return champion, history


def _start(champion, history):
    return ttft_policy.start(champion, [], protocol=layout_policy.PROTOCOL, routes=routes(),
                             parent=PARENT, active=PARENT, history=history, screen_binary=BINARY)


def _search(champion, history, *, fault=None):
    screen = _start(champion, history)
    rows = screen["rows"]
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(rows) < 30
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _sample(plan, binary, {2: 100., 3: 98., 4: 130.})
        sample["decode"] = [10.] * 10
        panel = sample["mixed"]
        panel["split_digests"] = ["a"*64, "b"*64]
        if "layout" in plan:
            cap = plan.get("short", 2)
            calls = 39 * {2: 10, 3: 7, 4: 6}[cap]
            sample["execution"]["short_calls"] = [0]*8 + [calls, calls]
            delayed = {2: (11, 12), 3: (9, 9), 4: (7, 9)}[cap]
            if "lead" in plan:
                delayed = (11, 11)
                panel["leads"] = [1, 1]
            panel["short_calls"] = [39*n for n in delayed]
            # Cap 3 wins the mixed comparison. Only its second repeat has
            # a width-two loss. Both perturbations preserve the wave mean.
            if cap == 3 and any(row["plan"] == plan for row in rows):
                if fault == "p95":
                    sample["first_ms"][:2] = [[64., 64.], [96., 96.]]
                    sample["prefill"][:2] = sample["p95"][:2] = [64., 96.]
                if fault == "throughput":
                    sample["decode"][:2] = [12., 8.]
        rows.append({"plan": plan, "sample": sample})
    selected = evolution.winner(screen)
    evolution.validate_screen(screen, selected, champion, history=history)
    return screen, selected


@pytest.mark.parametrize("fault", ["p95", "throughput"])
def test_slow_width_two_repeat_changes_the_final_choice_only_on_the_new_profile(fault):
    legacy, old = _search(*_setup(legacy=True), fault=fault)
    assert "dual" not in legacy["wave"] and "dual_loss" not in legacy["feedback"]
    assert old["short"] == 3
    champion, history = _setup()
    screen, plan = _search(champion, history, fault=fault)
    assert screen["wave"]["dual"] == arrival_policy.DUAL and plan["layout"]["dual"] is True
    assert "short" not in plan
    assert sum(row["plan"].get("short") == 3 for row in screen["rows"]) == 2
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, dict(plan, short=3), champion, history=history)


def test_each_wave_uses_its_own_faster_control_even_when_their_order_reverses():
    screen = _start(*_setup())
    plan = screen["baseline"]
    controls = [_sample(plan, BINARY, {2: 100.}) for _ in range(2)]
    samples = deepcopy(controls)
    controls[0]["p95"][:2], controls[1]["p95"][:2] = [70., 120.], [90., 100.]
    samples[0]["p95"][:2], samples[1]["p95"][:2] = [70., 99.], [69., 102.]
    for row in samples + controls:
        for i in (0, 1):
            row["prefill"][i] = row["p95"][i]
            row["first_ms"][i] = [row["p95"][i]] * 2
        ttft_policy.check_sample(row)
    expected = log(102/100)
    assert ttft_policy._dual_penalty(screen, samples, controls, plan) == pytest.approx(expected)
    assert ttft_policy._dual_penalty(screen, samples[::-1], controls[::-1], plan) == pytest.approx(expected)


def _loss(champion, history):
    layout = _start(champion, history)["layout"]
    row = _veto(champion, layout, mixed=[[0., 0.], [0., 0.]])
    feedback = row["feedback"]
    feedback["panels"]["capacity"] = [[0.] * 3, [0.] * 3]
    feedback["orders"][0][1:3] = [-.008, -.4]
    feedback["orders"][1][1:3] = [-.003, -.3]
    return row


def test_repeated_loss_changes_the_burst_nomination_and_replays_against_history():
    champion, history = _setup()
    assert _search(champion, history)[1]["burst"] == 0
    history.append(_loss(champion, history))
    screen, plan = _search(champion, history)
    assert plan["burst"] == 1
    assert screen["feedback"]["dual_loss"] == [[.0006, round(log(1.2)/5, 9)], [0., 0.]]
    for section, key in (("feedback", "dual_loss"), ("wave", "dual")):
        changed = deepcopy(screen)
        del changed[section][key]
        with pytest.raises(ValueError, match="history"):
            evolution.validate_screen(changed, plan, champion, history=history)
    with pytest.raises(ValueError, match="history"):
        evolution.validate_screen(screen, plan, champion, history=history[:-1])


def test_dual_margins_need_two_orders_of_the_same_metric_on_the_same_branch():
    champion, history = _setup()
    row = _loss(champion, history)
    split = deepcopy(row)
    first, second = split["feedback"]["orders"]
    first[1], second[2] = .01, 0.
    for suffix in ([split], [row, history[0]], [dict(row, champion="b"*64)]):
        assert _start(champion, history + suffix)["feedback"]["dual_loss"] == [[0., 0.], [0., 0.]]
    with pytest.raises(ValueError, match="repeated"):
        _start(champion, history + [row, row])
    row["feedback"]["orders"][1][1] = True
    with pytest.raises(ValueError, match="feedback vector"):
        _start(champion, history + [row])


@pytest.mark.parametrize("field", ["dual_dispatch", "prefill_rendezvous", "continuation", "stream_dispatch"])
def test_partial_or_unknown_dispatch_profiles_are_rejected(field):
    champion, history = _setup()
    champion["runtime"][field] = "unknown"
    with pytest.raises(ValueError):
        _start(champion, history)
