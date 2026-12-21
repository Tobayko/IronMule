"""Simulated timings drive search and replay only. They never qualify a worker."""
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
from test_dual_policy import _setup, _start
from test_mixed_policy import _sample
from test_wave_policy import BINARY

from ironmule import arrival_policy, evolution, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import generations

ADVICE = {"source": "a" * 64, "loads": {"2": {"stripe": 32, "burst": 1, "packed": 1}}}


def _scope():
    scope, history = _setup()
    scope["runtime"].update(parity_dispatch=arrival_policy.PARITY, load_dispatch=wave_policy.LOAD,
                            load_advice=deepcopy(ADVICE))
    return scope, history


def _measurement(plan, binary, fault, repeat):
    sample = _sample(plan, binary, {2: 100.})
    panel = sample["mixed"]
    panel["split_digests"] = ["a"*64, "b"*64]
    if "layout" not in plan:
        return sample
    info = sample["execution"]
    info["short_calls"] = [0]*8 + [390, 390]
    panel["short_calls"] = [429, 468]
    mapping = plan["stripe_map"]
    for i, (n, stripe) in enumerate(zip(wave_policy.COLUMNS, mapping, strict=True)):
        for j in (2*i, 2*i+1):
            info["stripe_calls"][j][n] = 39 if stripe else 0
            sample["decode"][j] = 7. if stripe == (8, 16, 32)[i] else 10.
    if mapping == [16]*3 and repeat:
        if fault == "split":
            panel["split_digests"][1] = "c"*64
        if fault == "drift":
            sample["decode"][2:4] = [9.99]*2
    if "bins" in plan:
        panel["bin_moves"] = [1, 0] if fault == "inactive" and repeat else [1, 1]
        panel["first_ms"] = [[50.]*16, [60.]*16]
        panel["elapsed"] = [200., 210.]
        if fault == "slow":
            sample["decode"][4] = 40.
    if not plan["burst"] and "bins" in plan and fault == "no_burst":
        panel["first_ms"] = [[25.]*16, [30.]*16]
        panel["elapsed"] = [100., 110.]
    return sample


def _run(*, fault=None, tried=()):
    champion, history = _scope()
    screen = _start(champion, history)
    screen["tried"] = list(tried)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        data = _measurement(plan, binary, fault, seen[key])
        screen["rows"].append({"plan": plan, "sample": data})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


def test_measured_grid_combines_distinct_columns_and_replays_both_controls():
    champion, _, screen, win = _run()
    first = screen["rows"][1]["plan"]
    assert first["packed"] == 1 and first["stripe_map"] == [32]*3
    assert win["stripe_map"] == [8, 16, 32] and win["bins"] == 1
    assert wave_policy.load_enabled(champion, win)
    assert not wave_policy.load_enabled(champion, None)
    assert not any(row["plan"].get("lead") for row in screen["rows"])
    assert any("bins" in r["plan"] and not r["plan"]["burst"] for r in screen["rows"])
    assert _run(tried=[win])[-1] != win


@pytest.mark.parametrize("fault", ["drift", "split"])
def test_worse_repeat_or_wrong_answer_keeps_native_column(fault):
    assert _run(fault=fault)[-1]["stripe_map"] == [8, 0, 32]


@pytest.mark.parametrize("fault", ["slow", "inactive"])
def test_placement_needs_both_activations_and_retained_throughput(fault):
    assert "bins" not in _run(fault=fault)[-1]


def test_burst_off_counterprobe_can_win():
    win = _run(fault="no_burst")[-1]
    assert not win["burst"] and win["bins"] == 1


@pytest.mark.parametrize("fault", ["advice", "missing", "counter", "parent", "device", "order"])
def test_replay_rejects_tampering(fault):
    champion, history, screen, win = _run()
    rows = screen["rows"]
    if fault == "advice":
        screen["wave"]["advice"] = None
    if fault == "missing":
        rows.pop(-1)
    if fault == "counter":
        next(r for r in rows if "bins" in r["plan"])["sample"]["mixed"]["bin_moves"] = [True, 1]
    if fault == "parent":
        rows[0]["sample"]["digest"] = "0"*64
    if fault == "device":
        champion["hardware"]["device_sha256"] = "d"*64
    if fault == "order":
        rows[2], rows[3] = rows[3], rows[2]
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, win, champion, history=history)


def test_runtime_pins_only_compact_advice(monkeypatch):
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.setenv("IRONMULE_LOAD_ADVICE", encode(ADVICE).decode())
    with patch.object(generations.cuda_dream, "_scope", return_value={"runtime": {"group_equal_prompts": True}}):
        runtime = generations.binding(None)["runtime"]
        assert runtime["load_advice"] == ADVICE and runtime["load_dispatch"] == wave_policy.LOAD
        for raw in ('{"source":"x","source":"y"}', "null", "x"*2049, '{"loads":{}}'):
            monkeypatch.setenv("IRONMULE_LOAD_ADVICE", raw)
            with pytest.raises(ValueError):
                generations.binding(None)
