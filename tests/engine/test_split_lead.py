"""Fresh repeats and exact per-wave output binding for conditional early admission."""

from copy import deepcopy

import pytest
from test_burst_counterprobe import _setup_parent
from test_layout_generation import routes
from test_mixed_policy import _sample
from test_wave_policy import BINARY, PARENT

from ironmule import evolution, layout_policy, mixed_policy, ttft_policy
from ironmule._experience_store import encode


def _search(*, failure="shallow", alternative=None, fixed=False):
    champion, history = _setup_parent()
    champion["runtime"]["mixed_lead"] = mixed_policy.DEEP
    if not fixed:
        champion["runtime"].pop("burst_counterprobe")
    s = ttft_policy.start(
        champion,
        [],
        protocol=layout_policy.PROTOCOL,
        parent=PARENT,
        routes=routes(),
        history=history,
        active=PARENT,
        screen_binary=BINARY,
    )
    while (plan := evolution.next_plan(s)) is not None:
        assert len(s["rows"]) < 30
        first = not any(r["plan"] == plan for r in s["rows"])
        binary = champion["binary"] if plan == s["baseline"] else BINARY
        sample = _sample(plan, binary, {2: 100.0, 3: 180.0, 4: 170.0})
        panel = sample["mixed"]
        panel["split_digests"] = ["a" * 64, "b" * 64]
        if plan.get("lead") == 1:
            panel["leads"] = [1, 1]
            if failure == "both":
                panel["split_digests"] = ["0" * 64, "0" * 64]
            elif failure == "deep":
                panel["split_digests"][1] = "0" * 64
            elif failure != "neither" and (failure != "once" or first):
                panel["split_digests"][0] = "0" * 64
            if failure == "regular":
                sample["digest"] = "0" * 64
            if failure != "neither" and (failure != "once" or first):
                panel["digest"] = "e" * 64
        if plan.get("lead") == 2:
            panel["leads"] = [0, 1]
            panel["first_ms"][1] = [10.0] * 16
            if not first:
                if alternative == "wrong-split":
                    panel["split_digests"][1] = "e" * 64
                if alternative == "wrong-combined":
                    panel["digest"] = "e" * 64
                if alternative == "slow":
                    sample["decode"] = [14.0] * 10
                if alternative == "higher-cost":
                    panel["first_ms"][1] = [140.0] * 16
                if alternative == "inactive":
                    panel["leads"] = [1, 1]
        s["rows"].append({"plan": plan, "sample": sample})
    result = evolution.winner(s)
    evolution.validate_screen(s, result, champion, history=history)
    return champion, history, s, result


def test_cold_deep_admission_requires_two_matching_repeats_and_both_depths():
    champion, history, s, choice = _search()
    assert [r["plan"].get("lead") for r in s["rows"][-4:]] == [1, 1, 2, 2]
    assert (
        choice == s["rows"][-1]["plan"]
        and choice["lead"] == 2
        and len(encode(choice)) <= 512
    )
    assert dict(choice, lead=1) == s["rows"][-3]["plan"]
    for index in (0, -1, -2, -3, -4):
        bad = deepcopy(s)
        bad["rows"][index]["sample"]["mixed"].pop("split_digests")
        with pytest.raises(ValueError):
            evolution.validate_screen(bad, choice, champion, history=history)
    for wrong in (
        True,
        ["f" * 64],
        ["x" * 64, "b" * 64],
        ["a" * 64, 0],
        ["b" * 64, "a" * 64],
    ):
        bad = deepcopy(s)
        bad["rows"][-2]["sample"]["mixed"]["split_digests"] = wrong
        with pytest.raises(ValueError):
            evolution.validate_screen(bad, choice, champion, history=history)
    with pytest.raises(ValueError):
        evolution.validate_screen(
            dict(s, rows=s["rows"][:-1]), choice, champion, history=history
        )


@pytest.mark.parametrize("failure", ["deep", "both", "regular", "neither", "once"])
def test_mismatched_deep_or_ambiguous_evidence_cannot_trigger_more_work(failure):
    _, _, s, result = _search(failure=failure)
    assert not any(r["plan"].get("lead") == 2 for r in s["rows"])
    assert "lead" not in result


@pytest.mark.parametrize(
    "alternative", ["wrong-split", "wrong-combined", "slow", "higher-cost"]
)
def test_no_win_after_a_single_bad_deep_repeat(alternative):
    _, _, s, result = _search(alternative=alternative)
    assert "lead" not in result
    assert s["rows"][-1]["plan"]["lead"] == 2


def test_wrong_depth_dispatch_invalidates_even_a_fast_candidate():
    with pytest.raises(ValueError, match="lead"):
        _search(alternative="inactive")


def test_fixed_counterprobe_keeps_six_observations_and_validates_split_order():
    champion, history, s, choice = _search(fixed=True)
    assert len(s["rows"]) == 6 and choice["burst"] == 0
    s["rows"][1]["sample"]["mixed"]["split_digests"].reverse()
    with pytest.raises(ValueError, match="mixed"):
        evolution.validate_screen(s, choice, champion, history=history)
