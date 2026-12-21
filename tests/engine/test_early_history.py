"""Replay held FIFO suffixes without granting authority to synthetic or public evidence."""
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from test_load_memory import _rebind, study  # noqa: F401
from test_partial_watch import (
    _candidate,
    _wide,
    archive,  # noqa: F401
    cuda_trial,  # noqa: F401
    load_trial,  # noqa: F401
    native_trial,  # noqa: F401
    parity_trial,  # noqa: F401
)
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_tail_history import _record

from ironmule import load_memory, wave_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import early_history, paired_35b, paired_watch

PUBLIC = Path(__file__).resolve().parents[2] / "lab/portable_gpu/results/rtx-a6000-mixed-tail-20261221.json"


@pytest.fixture
def attempts():
    # Only exercise pattern selection here. The CLI must reject this file.
    pairs = []
    for candidate in json.loads(PUBLIC.read_bytes())["comparisons"][1:]:
        orders = candidate["timings"]
        gains = [{k: load_memory._gains(t, k) for k in ("4", "quality")} for t in orders]
        held = [o["arrivals"]["B"]["quality"]["partial_events_by_wave"][0] for o in orders]
        pairs.append((candidate["strategy"], gains, held))
    return pairs


def test_count_only_the_two_losses_with_a_verified_hold(attempts):
    assert sum(o["quality"]["ttft_p95_ms"] < 0 for _, gains, _ in attempts for o in gains) == 4
    assert early_history._fit(attempts) == {
        "dispatch": "pre-reader-v1", "held_orders": 4, "adverse_held_orders": 2, "improved_four_orders": 6}
    with pytest.raises(ValueError):
        early_history.derive(PUBLIC, sha(PUBLIC.read_bytes()))


@pytest.mark.parametrize("fault", ["zero setup", "four tie", "four loss", "one candidate", "one order",
                                   "missing hold", "two groups", "mixed tie"])
def test_abstain_without_independent_support_in_both_orders(attempts, fault):
    _, first, groups = attempts[0]
    if fault == "zero setup":
        trace = groups[1][0]["dispatch"]
        trace["ready_us"] = trace["sent_us"]
    elif fault.startswith("four"):
        # A loss on a wave *without* a hold still matters.
        attempts[1][1][1]["4"]["ttft_p95_ms"] = 0. if fault == "four tie" else -.001
    elif fault == "one candidate":
        first[1]["quality"]["ttft_p95_ms"] = -.01
        attempts[2][1][1]["quality"]["ttft_p95_ms"] = .01
    elif fault == "one order":
        attempts[1][1][0]["quality"]["ttft_p95_ms"] = -.01
        attempts[2][1][1]["quality"]["ttft_p95_ms"] = .01
    elif fault == "missing hold":
        groups[1].clear()
    elif fault == "two groups":
        groups[1].append(deepcopy(groups[1][0]))
    else:
        first[0]["quality"]["ttft_p95_ms"] = 0.
    assert early_history._fit(attempts) is None


@pytest.mark.parametrize("fault", ["duplicate", "missing", "bool", "negative", "nan"])
def test_no_substitution_or_invalid_setup_interval(attempts, fault):
    dispatch = attempts[0][2][0][0]["dispatch"]
    if fault == "duplicate":
        attempts[1] = deepcopy(attempts[0])
    elif fault == "missing":
        attempts[1][2].pop()
    elif fault == "bool":
        dispatch["sent_us"] = True
    elif fault == "negative":
        dispatch["ready_us"] = dispatch["sent_us"] - 1
    else:
        attempts[2][1][1]["quality"]["ttft_p95_ms"] = float("nan")
    with pytest.raises(ValueError):
        early_history._fit(attempts)


@pytest.fixture
def evidence(partial_trial):  # noqa: F811
    data = partial_trial
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(tail_dispatch=wave_policy.TAIL, tail_advice={
            "source": "c"*64, "mixed_orders": 2, "four_orders": 1, "split": 7})
    orders = []
    for period in data["rounds"]:
        event = deepcopy(_wide(_candidate(period))[0])
        panel = {"partial_count": 1, "partial_enabled": True, "partial_events_by_wave": [[event], []]}
        orders.append({"arrivals": {"B": {"quality": panel}}})
    return data, orders


@pytest.mark.parametrize("fault", ["summary", "unmatched", "wrong width", "copy cap", "consumers", "other wave"])
def test_signed_summary_cannot_replace_the_actual_fifo_trace(evidence, fault):
    data, orders = evidence
    assert [len(group) for group in early_history._held(data, orders)] == [1, 1]
    waves = orders[1]["arrivals"]["B"]["quality"]["partial_events_by_wave"]
    if fault == "summary":
        waves[0][0]["dispatch"]["ready_us"] += 1
    elif fault == "other wave":
        waves.reverse()
    else:
        # Change both summary and raw marker so matching JSON alone cannot pass.
        row = _wide(_candidate(data["rounds"][1]))[0]
        if fault == "consumers":
            row["dispatch"]["consumers"] += 1
        else:
            row["partial"][{"unmatched": "matched", "wrong width": "width", "copy cap": "max_tokens"}[fault]] += 1
        waves[0][0] = deepcopy(row)
    with pytest.raises(ValueError):
        early_history._held(data, orders)


def test_replay_rejects_a_rewritten_control_or_lowered_watcher_floor(evidence):
    data, _ = evidence
    data["watch_history"].append({"at_ns": 10, "champion": "origin", "shape": data["scope"]["shape"],
                                  "status": "passed", "control_spread": .06, "performance_regression": False})
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "veto", verdict["reasons"]
    gain = verdict["learning"]["minimum_gain"]
    assert gain == .06
    floors = {"output_tps": max(.02, gain), "ttft_p50_ms": .01}
    trial = {"status": "veto", "diagnosis": {"strict_gain_floors": floors, "reasons": verdict["reasons"]},
             "minimum_gain": gain, "strategy": data["scope"]["strategy"],
             "shape": data["scope"]["shape"], "parent": "1"*64, "active": "1"*64}
    raw = {"qualified": False, "reasons": verdict["reasons"], "throughput_floor": floors["output_tps"],
           "max_perplexity_ratio_upper": 1.001, "orders": [_record(p) for p in data["rounds"]]}
    history = data["watch_history"]
    assert len(early_history._verdict(data, trial, raw, deepcopy(history))) == 2
    with pytest.raises(ValueError):
        early_history._verdict(data, trial, dict(raw, throughput_floor=.02), deepcopy(history))
    raw["orders"][0]["per_load"]["AA"]["4"]["ttft_p95_ms"] += 1
    with pytest.raises(ValueError):
        early_history._verdict(data, trial, raw, deepcopy(history))


def test_cli_checks_scope_and_does_not_reuse_older_advice(study, tmp_path, monkeypatch, capsys):  # noqa: F811
    study["scope"]["workloads"] = [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]
    _rebind(study)
    path = tmp_path / "measurement.json"
    path.write_bytes(encode(study))
    digest = sha(path.read_bytes())
    monkeypatch.setattr(sys, "argv", ["early_history", str(path), "--sha256", digest])
    early_history.main()
    assert capsys.readouterr().out == "null\n"
    with pytest.raises(ValueError):
        early_history.derive(path, "d"*64)
    study["scope"]["workloads"].reverse()
    _rebind(study)
    path.write_bytes(encode(study))
    with pytest.raises(ValueError):
        early_history.derive(path, sha(path.read_bytes()))
