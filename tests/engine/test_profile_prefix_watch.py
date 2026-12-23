"""Synthetic full HTTP replay. An earlier or serial launch must never qualify a split."""
from contextlib import contextmanager
from copy import deepcopy

import pytest
from test_before_send import _cases, study  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_short_wave_watch import _candidate

from ironmule import ttft_policy
from lab.portable_gpu import (
    generation_build,
    paired_watch,
    profile_trial,
    profile_watch,
    trial_worker,
)


@pytest.fixture
def split(study):  # noqa: F811
    data, update = study
    for obj in (data["scope"]["runtime"], data["champion"]["runtime"]):
        obj["paired_prefix"] = ttft_policy.PREFIX
        obj["profile_mmq"].update(version=ttft_policy.PREFIX_VERSION, header=profile_trial.PREFIX_HEADER,
                                  build=profile_trial.PREFIX_BUILD)
    history = data["watch_history"]
    screen = ttft_policy.start(data["champion"], [], protocol=ttft_policy.POOLED,
                               active=history[0]["active"], history=history)
    for row in data["screen"]["rows"]:
        assert ttft_policy.next_plan(screen) == row["plan"]
        if row["plan"] != screen["baseline"]:
            row["sample"]["prefix_dispatch"] = {"steps": 1, "j8": 78, "j16": 0}
        screen["rows"].append(row)
    assert ttft_policy.next_plan(screen) is None
    data["screen"] = screen
    data["confirmation"]["prefix_dispatch"] = {"steps": 1, "j8": 78, "j16": 0}
    for i in range(2):
        arm = _candidate(data, i)
        first, tail = arm["result"]["quality_waves"]
        for state in [arm["before"], *(w["worker"] for w in arm["result"]["copy_waves"]),
                      first["worker"], tail["worker"]]:
            state["prefill"].update(profile_mmq_sha256=profile_trial.PREFIX_HEADER,
                                    profile_pair_prefix=int(state is tail["worker"]))
        tail["worker"]["prefill"]["profile_mmq_calls"] = first["worker"]["prefill"]["profile_mmq_calls"] + 78
        arm["after"] = deepcopy(tail["worker"])
    return data, update


def test_complete_search_and_both_orders_replay(split):
    data, _ = split
    screen = data["screen"]
    assert profile_watch.assigned(data["scope"]) and not profile_watch.assigned(data["champion"])
    assert ttft_policy.winner(screen) == data["scope"]["strategy"]
    assert sum(row["plan"] == screen["baseline"] for row in screen["rows"]) == 2
    assert all(("prefix_dispatch" in r["sample"]) == (r["plan"] != screen["baseline"]) for r in screen["rows"])
    assert all(row[-1] == 78 for row in profile_watch.verify(data))
    result = paired_watch.judge(data)
    assert result["status"] == "passed", result
    assert [r["prefix_dispatch"] for r in result["rounds"]] == [1, 1]


@pytest.mark.parametrize("order", [0, 1])
def test_missing_second_control_in_either_period_is_invalid(split, order):
    data, _ = split
    arms = data["rounds"][order]["arms"]
    assert arms.pop()["name"] == "AA"
    assert paired_watch.judge(data)["status"] == "invalid"


@pytest.mark.parametrize("order", [0, 1])
def test_successful_serial_short_first_is_still_a_veto(split, order):
    data, _ = split
    arm = _candidate(data, order)
    tail = arm["result"]["quality_waves"][-1]
    for state in (tail["worker"], arm["after"]):
        state["prefill"][profile_watch.PREFIX_FIELD] = 0
    assert profile_watch.short_deltas(data)[order][-1] == 1
    assert profile_watch.verify(data)[order][-1] == 78
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "veto" and any("inactive paired prefix" in r for r in verdict["reasons"])


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("fault", ["control", "AA", "absent", "bool", "excess", "missing_short", "warm",
                                   "earlier", "dropped", "j8", "j16", "fallback", "compact", "old_header"])
def test_corrupt_dispatch_cannot_hide_behind_final_totals(split, order, fault):
    data, _ = split
    arm = _candidate(data, order)
    first, tail = [w["worker"] for w in arm["result"]["quality_waves"]]
    pf = tail["prefill"]
    key = profile_watch.PREFIX_FIELD
    if fault in ("control", "AA"):
        control = "A" if fault == "control" else "AA"
        other = next(a for a in data["rounds"][order]["arms"] if a["name"] == control)
        other["result"]["copy_waves"][0]["worker"]["prefill"][key] = 0
    elif fault == "absent":
        pf.pop(key)
    elif fault == "bool":
        pf[key] = True
    elif fault == "excess":
        pf[key] = 2
    elif fault == "missing_short":
        pf[profile_watch.SHORT_FIELD] = 0
    elif fault == "warm":
        arm["before"]["prefill"].update(profile_pair_prefix=1, profile_pair_short=1)
    elif fault in ("earlier", "dropped"):
        first["prefill"].update(profile_pair_short=1, profile_pair_prefix=1)
        pf[key] = int(fault != "dropped")
    elif fault == "j8":
        pf[profile_watch.FIELD] -= 39
    elif fault == "j16":
        pf[profile_watch.PAIR_FIELD] += 39
    elif fault == "fallback":
        tail["fallback"] = 1
    elif fault == "compact":
        tail["compact"] -= 1
    else:
        pf[profile_watch.DIGEST_FIELD] = profile_watch.HEADER
    arm["after"] = deepcopy(tail)
    with pytest.raises(ValueError):
        profile_watch.inspect(data)
    assert not paired_watch.judge(data)["passed"]


@pytest.mark.parametrize("slot", ["confirmation", "incumbent", "screen", "winner", "tie", "long", "drain"])
def test_proof_covers_direct_controls_confirmation_and_original_gates(split, slot):
    data, update = split
    rows = data["screen"]["rows"]
    if slot == "confirmation":
        data[slot].pop("prefix_dispatch")
    elif slot == "incumbent":
        rows[0]["sample"]["prefix_dispatch"] = {"steps": 1, "j8": 78, "j16": 0}
    elif slot == "screen":
        del data["screen"]["paired_prefix"]
    elif slot == "winner":
        row = next(r for r in rows if r["plan"] == data["scope"]["strategy"])
        row["sample"]["prefix_dispatch"]["steps"] = True
    elif slot == "drain":
        update(1, mixed=False)
    else:
        rows = _candidate(data, 0)["result"]["quality_waves"][-1]["requests"]
        rows[0]["ttft_ms"], rows[1]["ttft_ms"] = (34, 30) if slot == "tie" else (36, 24)
    result = paired_watch.judge(data)
    assert not result["passed"]
    if slot in ("tie", "long", "drain"):
        gate = {"tie": "median TTFT", "long": "maximum TTFT", "drain": "pre-send"}[slot]
        assert any(gate in reason for reason in result["reasons"])


@pytest.mark.parametrize("receipt", profile_trial.PREVIOUS_BEFORE)
@pytest.mark.parametrize("side", ["profile_mmq", "profile_pair"])
def test_previous_panels_are_forbidden_even_on_the_same_card(split, receipt, side):
    data, _ = split
    scope = data["scope"]
    scope["runtime"][side]["panel"] = receipt
    with pytest.raises(ValueError):
        profile_watch.assigned(scope)


def test_frozen_http_worker_issues_panel_flags_only_to_the_challenger(split, monkeypatch, tmp_path):
    data, _ = split
    flags = {
        "IRONMULE_PROFILE_PREFIX": profile_watch.PREFIX, "IRONMULE_PROFILE_SHORT": profile_watch.SHORT_WAVE,
        "IRONMULE_PROFILE_MMQ": data["scope"]["runtime"]["profile_mmq"]["panel"],
        "IRONMULE_PROFILE_PAIR": data["scope"]["runtime"]["profile_pair"]["panel"],
    }
    for key in flags:
        monkeypatch.setenv(key, "stale")

    @contextmanager
    def launch(*args, candidate, overrides, **kwargs):
        env = trial_worker._environment(candidate)
        env.update(overrides)
        yield {key: value for key, value in env.items() if key in flags and value is not None}

    monkeypatch.setattr(trial_worker, "worker", launch)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    for scope, candidate, enabled in ((data["champion"], False, False), (data["champion"], True, False),
                                      (data["scope"], False, False), (data["scope"], True, True)):
        native = {k: scope["binary"][v] for k, v in generation_build.NATIVE.items()}
        state = {"native": native}
        if enabled:
            state["strategy"] = scope["strategy"]
        monkeypatch.setattr(trial_worker, "snapshot", lambda _, row=state: row)
        with generation_build.worker(tmp_path, scope, tmp_path, tmp_path, candidate=candidate, timeout=1) as env:
            assert env == (flags if enabled else {})
