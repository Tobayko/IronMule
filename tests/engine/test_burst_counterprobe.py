"""Replay a nominated ablation and the transition to autonomous mixed search on synthetic samples."""

import copy
import json

import pytest
from test_layout_generation import routes
from test_mixed_policy import _sample
from test_ttft_continuation import _setup
from test_wave_policy import BINARY, PARENT

from ironmule import (
    arrival_policy,
    burst_probe,
    evolution,
    layout_policy,
    mixed_policy,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode, sha
from lab.portable_gpu import generations


def _setup_parent():
    champion, history = _setup(queued=True)
    champion.pop("strategy")
    champion.update(shape=[256, 64], gguf_sha256="b" * 64)
    layout = layout_policy.select(routes(), PARENT)
    seed = {
        "version": burst_probe.VERSION,
        "source": "a" * 64,
        "header": layout["sha256"],
        "routing": layout["routing"],
        "gguf_sha256": champion["gguf_sha256"],
        "shape": [256, 64],
        "plan": dict(
            ttft_policy.DEFAULT, stripe=32, packed=1, gather_map=[0] * 8, burst=1
        ),
    }
    champion["runtime"].update(
        arrival_policy=arrival_policy.DRAIN,
        mixed_policy=mixed_policy.VERSION,
        panel_feedback=ttft_feedback.PANELS,
        mixed_lead=mixed_policy.LEAD,
        burst_counterprobe=seed,
    )
    return champion, history


def _screen(champion, history, trials=(), fault=None):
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
        assert len(screen["rows"]) < 28
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _sample(plan, binary, {2: 100.0, 3: 180.0, 4: 170.0})
        if plan.get("lead"):
            sample["mixed"].update(
                leads=[1, 1], first_ms=[[20.0] * 16 for _ in range(2)]
            )
            if fault == "digest":
                sample["mixed"]["digest"] = "0" * 64
            if fault == "decode":
                sample["decode"] = [15.0] * 10
        screen["rows"].append({"plan": plan, "sample": sample})
    selected = evolution.winner(screen)
    evolution.validate_screen(screen, selected, champion, history=history)
    return screen, selected


def test_two_fresh_on_off_pairs_with_the_same_controls_are_mandatory():
    champion, history = _setup_parent()
    screen, off = _screen(champion, history)
    on = dict(off, burst=1)
    base = screen["baseline"]
    assert off["burst"] == 0 and off["layout"]["parent"] == PARENT
    assert [r["plan"] for r in screen["rows"]] == [base, on, off, off, on, base]
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, on, champion, history=history)
    for i in range(6):
        altered = copy.deepcopy(screen)
        altered["rows"].pop(i)
        with pytest.raises(ValueError):
            evolution.validate_screen(altered, off, champion, history=history)
        altered = copy.deepcopy(screen)
        altered["rows"][i]["sample"]["mixed"]["digest"] = "9" * 64
        with pytest.raises(ValueError):
            evolution.validate_screen(altered, off, champion, history=history)
    screen["wave"] = copy.deepcopy(screen["wave"])
    screen["wave"]["counterprobe"]["source"] = "0" * 64
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, off, champion, history=history)


@pytest.mark.parametrize(
    "key", ["gguf_sha256", "header", "routing", "shape", "result", "plan"]
)
def test_foreign_or_timed_counterprobe_is_rejected(key):
    champion, history = _setup_parent()
    seed = champion["runtime"]["burst_counterprobe"]
    seed[key] = {
        "shape": [128, 64],
        "result": 1.0,
        "plan": dict(seed["plan"], burst=True),
    }.get(key, "9" * 64)
    with pytest.raises(ValueError):
        _screen(champion, history)


@pytest.mark.parametrize("fault", [None, "digest", "decode"])
def test_veto_switches_to_new_autonomous_selection_with_checked_lead_repeats(fault):
    champion, history = _setup_parent()
    _, off = _screen(champion, history)
    history.append(
        {
            "status": "veto",
            "active": PARENT,
            "champion": PARENT,
            "strategy": sha(encode(off)),
        }
    )
    screen, choice = _screen(champion, history, [{"strategy": off}], fault)
    assert "counterprobe" not in screen["wave"] and choice != off
    assert bool(choice.get("lead")) == (fault is None)
    lead = screen["rows"][-1]["plan"]
    assert lead["lead"] == 1 and lead == screen["rows"][-2]["plan"]
    assert len(encode(lead)) <= 512
    screen["rows"][-1]["sample"]["mixed"]["leads"] = [1, 0]
    with pytest.raises(ValueError, match="lead"):
        evolution.validate_screen(screen, choice, champion, history=history)


def test_local_runtime_reads_only_bounded_unique_advice(tmp_path, monkeypatch):
    champion, _ = _setup_parent()
    seed = champion["runtime"]["burst_counterprobe"]
    path = tmp_path / "advice.json"
    monkeypatch.setattr(
        generations.cuda_dream,
        "_scope",
        lambda _: {"runtime": {"group_equal_prompts": True}},
    )
    monkeypatch.setenv("IRONMULE_BURST_COUNTERPROBE", str(path))
    path.write_text(json.dumps(seed))
    binding = generations.binding(None)["runtime"]
    assert (
        binding["burst_counterprobe"] == seed
        and binding["mixed_lead"] == mixed_policy.DEEP
    )
    for raw in ('{"source":"x",' + json.dumps(seed)[1:], json.dumps(seed) + " " * 4097):
        path.write_text(raw)
        with pytest.raises(ValueError):
            generations.binding(None)
