"""Isolate the decision to request two new probes. No fixture grants promotion."""

from contextlib import contextmanager
from copy import deepcopy
from math import log

import pytest
from test_layout_generation import routes
from test_mixed_policy import _sample
from test_short_layout import _layout, _setup, _veto
from test_wave_policy import BINARY, PARENT

from ironmule import evolution, layout_policy, mixed_policy, ttft_feedback, ttft_policy
from ironmule._experience_store import encode
from lab.portable_gpu import generation_build, generations


def setup_split():
    champion, history = _setup()
    champion["runtime"].update(mixed_lead=mixed_policy.SPLIT, group_equal_prompts=True)
    return champion, history


def search(*, broken=None):
    champion, history = setup_split()
    screen = ttft_policy.start(
        champion,
        [],
        protocol=layout_policy.PROTOCOL,
        routes=routes(),
        parent=PARENT,
        active=PARENT,
        history=history,
        screen_binary=BINARY,
    )
    rows = screen["rows"]
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(rows) < 30 and len(encode(plan)) <= 512
        sample = _sample(
            plan,
            BINARY if "layout" in plan else champion["binary"],
            {2: 100.0, 3: 180.0, 4: 170.0},
        )
        panel = sample["mixed"]
        panel.update(split_digests=["a" * 64, "b" * 64])
        mode = plan.get("lead")
        second = any(row["plan"] == plan for row in rows)
        if "layout" in plan:
            count = 39 * {2: 10, 3: 7, 4: 6}[plan.get("short", 2)]
            sample["execution"]["short_calls"] = [0] * 8 + [count, count]
            batches = (
                (11, 11)
                if mode in (1, 2)
                else {2: (11, 12), 3: (9, 9), 4: (7, 9)}[plan.get("short", 2)]
            )
            panel["short_calls"] = [39 * n for n in batches]
        if mode == 1:
            panel["leads"] = [1, 1]
            panel["digest"] = "0" * 64
            panel["split_digests"][1] = "e" * 64
            if broken == "contradiction" and second:
                panel["split_digests"] = ["e" * 64, "b" * 64]
            if broken == "greedy" and second:
                panel["greedy"] = False
        elif mode == 3:
            panel["leads"] = [1, 0]
            panel["first_ms"][0] = [10.0] * 16
            if broken == "slow" and second:
                sample["decode"] = [16.0] * 10
            if broken == "wrong" and second:
                panel["split_digests"][0] = "d" * 64
            if broken == "inactive" and second:
                panel["leads"] = [0, 1]
        rows.append({"plan": plan, "sample": sample})
    result = evolution.winner(screen)
    evolution.validate_screen(screen, result, champion, history=history)
    return champion, history, screen, result


def test_repeated_deep_only_failure_needs_fresh_shallow_pair():
    champion, history, s, selected = search()
    assert [r["plan"]["lead"] for r in s["rows"][-4:]] == [1, 1, 3, 3]
    assert selected == s["rows"][-1]["plan"] and selected["lead"] == 3
    for bad in (s["rows"][:-1], s["rows"][:-3] + s["rows"][-2:]):
        with pytest.raises(ValueError):
            evolution.validate_screen(
                dict(s, rows=bad), selected, champion, history=history
            )
    changed = deepcopy(champion)
    changed["runtime"]["mixed_lead"] = mixed_policy.DEEP
    with pytest.raises(ValueError):
        evolution.validate_screen(s, selected, changed, history=history)
    with pytest.raises(ValueError, match="lead"):
        search(broken="inactive")


@pytest.mark.parametrize("reason", ["contradiction", "greedy", "slow", "wrong"])
def test_split_never_uses_ambiguous_failed_or_slow_samples(reason):
    _, _, s, selected = search(broken=reason)
    assert "lead" not in selected
    assert sum(r["plan"].get("lead") == 3 for r in s["rows"]) == (
        0 if reason in ("greedy", "contradiction") else 2
    )


def test_same_metric_loss_uses_the_milder_of_both_controls_and_stays_local():
    champion, history = setup_split()
    layout = _layout(champion, history)
    row = _veto(champion, layout, mixed=[[0, 0], [0, 0]])
    extra = row["feedback"]["panels"]
    with pytest.raises(ValueError, match="capacity"):
        _layout(champion, history + [row])
    extra["capacity"] = [[-0.2, 0, 0], [0, -0.2, 0]]
    assert _layout(champion, history + [row]) == layout
    extra["capacity"] = [[-0.2, 0, 0], [-0.1, 0, 0]]
    assert _layout(champion, history + [row])["short_bits"] != layout["short_bits"]
    with pytest.raises(ValueError, match="capacity"):
        extra["capacity"][0][0] = True
        _layout(champion, history + [row])


def test_capacity_uses_stronger_control_and_never_credits_an_unseen_gain():
    champion, history, s, selected = search()
    b = dict.fromkeys(ttft_feedback.CAPACITY, 98)
    b.update(ttft_p50_ms=100, ttft_p95_ms=110)
    arms = {"A": dict(b, output_tps=100), "AA": dict(b, output_tps=102), "B": b}
    metrics = {
        k: {"candidate": 1, "stronger_control": 1} for k in ttft_feedback.METRICS
    }
    comparisons = [
        {
            "quality": arms,
            "performance": {str(w): metrics for w in ttft_feedback.WIDTHS},
        }
    ] * 2
    sample = s["rows"][-1]["sample"]
    f = ttft_feedback.observation(s, selected, sample, comparisons)
    assert f["panels"]["capacity"] == [[round(log(98 / 102), 9), 0, 0]] * 2
    veto = _veto(champion, selected["layout"], mixed=[[0, 0], [0, 0]])
    veto["feedback"] = f
    model = ttft_feedback.fit(s, PARENT, history + [veto], panels=True)
    loss = model["panels"]["capacity_loss"]
    assert loss[selected["burst"]] == pytest.approx(log(102 / 98) / 5)
    assert loss[1 - selected["burst"]] == 0
    assert (
        ttft_feedback.penalty(model, [sample], [sample], burst=selected["burst"])
        >= loss[selected["burst"]]
    )


def test_frozen_candidate_alone_receives_split_protocol(tmp_path, monkeypatch):
    champion, _ = setup_split()
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.setattr(
        generations.cuda_dream,
        "_scope",
        lambda _: {"runtime": {"group_equal_prompts": True}},
    )
    assert generations.binding(None)["runtime"]["mixed_lead"] == mixed_policy.SPLIT
    strategy = dict(ttft_policy.DEFAULT, layout=_layout(*setup_split()), lead=3)
    scope = dict(champion, strategy=strategy)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    snapshot = {"native": layout_policy.native(scope["binary"])}
    monkeypatch.setattr(generation_build.trial_worker, "snapshot", lambda _: snapshot)
    options = []

    @contextmanager
    def launch(*args, **kwargs):
        options.append(kwargs["overrides"])
        yield "local"

    monkeypatch.setattr(generation_build.trial_worker, "worker", launch)
    for candidate in (False, True):
        if candidate:
            snapshot["strategy"] = strategy
        with generation_build.worker(
            tmp_path, scope, None, tmp_path, candidate=candidate, timeout=1
        ):
            assert options[-1].get("IRONMULE_MOE_LEAD_PROTOCOL") == (
                mixed_policy.SPLIT if candidate else None
            )
