"""Synthetic timing and tamper cases for the bounded short-prefill extension."""

import copy
from collections import Counter

import pytest
from test_layout_generation import routes
from test_ttft_continuation import _setup
from test_wave_policy import BINARY, PARENT, device_sample

from ironmule import (
    arrival_policy,
    evolution,
    layout_policy,
    mixed_policy,
    moe_codegen,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode, sha
from lab.portable_gpu import trial_worker


def _sample(plan, binary, delays):
    data = device_sample(plan, binary)
    cap = plan.get("short", 2)
    pairs, triples, quads = mixed_policy.GROUPS[cap]
    t = delays[cap]
    data["pairs"] = pairs
    data["mixed"] = {
        "greedy": True,
        "digest": "f" * 64,
        "split": [2, 10],
        "triples": triples,
        "quads": quads,
        "first_ms": [[t] * 16, [t * 1.1] * 16],
        "elapsed": [t + 150, t * 1.1 + 150],
    }
    return data


def _screen(delays, *, reject=None, inherited=False, long_parent=False, bad_decode=None, alternate=None):
    champion, history = _setup(queued=True)
    champion["runtime"].update(
        arrival_policy=arrival_policy.DRAIN,
        mixed_policy=mixed_policy.VERSION,
        panel_feedback=ttft_feedback.PANELS,
    )
    trials = []
    if long_parent:
        champion["strategy"] = dict(ttft_policy.DEFAULT, triple=1)
        history[-1]["strategy"] = sha(encode(champion["strategy"]))
        trials.append({"strategy": champion["strategy"]})
    elif inherited:
        champion["strategy"]["short"] = 4
        trials.append({"strategy": champion["strategy"]})
    else:
        champion.pop("strategy")
    screen = ttft_policy.start(
        champion,
        trials,
        protocol=layout_policy.PROTOCOL,
        routes=routes(),
        parent=PARENT,
        screen_binary=BINARY,
        active=PARENT,
        history=history,
    )
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 24
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _sample(plan, binary, delays)
        if plan["triple"]:
            sample.update(triples=16, pairs=16)
        if bad_decode is not None and len(screen["rows"]) == 1:
            sample["mixed"]["digest"] = "b" * 64
            sample["decode"][2:4] = [bad_decode] * 2
        if alternate is not None:
            if "short" in plan:
                sample["mixed"]["greedy"] = False
            if len(screen["rows"]) >= 21:
                sample["mixed"]["first_ms"] = [[25.0] * 16 for _ in range(2)]
                if alternate == "wrong":
                    sample["mixed"]["digest"] = "0" * 64
                if alternate == "slow":
                    sample["decode"] = [19.0] * 10
        if plan.get("short") == 4 and reject:
            if reject == "throughput":
                sample["decode"] = [28.0] * 10
            else:
                sample["mixed"][reject] = False if reject == "greedy" else "0" * 64
        screen["rows"].append({"plan": plan, "sample": sample})
    choice = evolution.winner(screen)
    evolution.validate_screen(screen, choice, champion, history=history)
    return screen, choice, champion, history


@pytest.mark.parametrize("target", [2, 3, 4])
def test_two_measured_short_repeats_keep_decode_operator_and_bind_to_native_plan(
    target,
):
    screen, chosen, _, _ = _screen(
        {i: 80.0 if i == target else 180.0 for i in [2, 3, 4]}
    )
    assert chosen.get("short", 2) == target
    assert chosen["stripe_map"] == [0, 8, 32]
    assert len(screen["rows"]) == 21
    anchor = {k: v for k, v in chosen.items() if k != "short"}
    final = screen["rows"][-6:]
    assert Counter(row["plan"].get("short", 2) for row in final) == {2: 2, 3: 2, 4: 2}
    assert all(
        {k: v for k, v in row["plan"].items() if k != "short"} == anchor
        for row in final
    )
    assert moe_codegen._plan(chosen) == chosen
    assert len(encode(chosen)) <= 512
    assert trial_worker.STRATEGY_ENV["short"] == "IRONMULE_MOE_SHORT"


@pytest.mark.parametrize("reject", ["throughput", "greedy", "digest"])
def test_fast_but_ineligible_four_reverts_to_better_eligible_choice(reject):
    _, chosen, _, _ = _screen({2: 200.0, 3: 150.0, 4: 70.0}, reject=reject)
    assert chosen["short"] == 3


def test_new_parent_may_retune_short_cap_without_forgetting_its_own_policy():
    screen, _, champion, _ = _screen({2: 200.0, 3: 65.0, 4: 170.0}, inherited=True)
    assert (
        screen["baseline"] == champion["strategy"] and screen["baseline"]["short"] == 4
    )
    assert len(screen["rows"]) <= 23
    assert all("mixed" in row["sample"] for row in screen["rows"])


def test_partial_or_transplanted_evidence_cannot_authorize_short_dispatch():
    original, winner, champion, history = _screen({2: 200.0, 3: 130.0, 4: 70.0})
    for key, value in (
        ("triples", 5),
        ("quads", True),
        ("split", [2, 11]),
        ("greedy", False),
        ("digest", "0" * 64),
        ("elapsed", [100.0, float("nan")]),
        ("first_ms", [[1.0] * 16, [2.0] * 15]),
    ):
        screen = copy.deepcopy(original)
        screen["rows"][-1]["sample"]["mixed"][key] = value
        with pytest.raises(ValueError):
            evolution.validate_screen(screen, winner, champion, history=history)
    for k in ("short", "mixed"):
        screen = copy.deepcopy(original)
        if k == "short":
            screen["rows"][-1]["plan"].pop(k)
        else:
            screen["rows"][0]["sample"].pop(k)
        with pytest.raises(ValueError):
            evolution.validate_screen(screen, winner, champion, history=history)
    for bad in [True, 2, 3.0, 5, "4"]:
        with pytest.raises(ValueError):
            moe_codegen._plan(dict(winner, short=bad))
    with pytest.raises(ValueError):
        moe_codegen._plan(dict(ttft_policy.DEFAULT, short=3))


def test_wrong_staggered_answers_cannot_train_the_column_map():
    def replay(value):
        screen, choice, _, _ = _screen({2: 80.0, 3: 140.0, 4: 170.0}, bad_decode=value)
        assert not ttft_policy._matching(screen["rows"][1], screen["rows"][0]["sample"])
        return choice, [row["plan"] for row in screen["rows"]]

    assert replay(9.6) == replay(10.3)


def test_transition_from_a_long_triple_parent_binds_both_frozen_controls():
    screen, choice, champion, history = _screen({2: 180.0, 3: 80.0, 4: 170.0}, long_parent=True)
    controls = [r for r in screen["rows"] if r["plan"] == champion["strategy"]]
    assert len(controls) == 2 and choice["triple"] == 0 and choice["short"] == 3
    assert all(r["sample"]["triples"] == 16 and r["sample"]["pairs"] == 16 for r in controls)
    controls[1]["sample"]["mixed"]["triples"] = 1
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, choice, champion, history=history)


@pytest.mark.parametrize("alternate", ["better", "slow", "wrong"])
def test_wide_failures_trigger_paired_admission_comparison(alternate):
    screen, choice, champion, history = _screen({2: 190.0, 3: 80.0, 4: 70.0}, alternate=alternate)
    previous = screen["rows"][15]["plan"]
    other = dict(previous, burst=1 - previous["burst"])
    assert [r["plan"] for r in screen["rows"][21:]] == [other, other]
    assert choice == (other if alternate == "better" else previous)
    assert "short" not in choice
    screen["rows"].pop()
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, choice, champion, history=history)
