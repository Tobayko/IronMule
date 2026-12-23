"""Historical ranking and independent proof of wake-triggered joins in both orders."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_paired_watch import archive  # noqa: F401
from test_short_wave_watch import _candidate, _trial

from ironmule import ttft_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import paired_watch, profile_trial, profile_watch, trial_worker


def _costs():
    return profile_trial.wake_advice(profile_trial.WAVES.read_bytes(), profile_trial.SERVICE.read_bytes())


def test_prior_losses_change_ranking_only_for_matching_plans():
    data = _costs()
    assert data == [[8, 0, 0, 66562], [32, 1, 0, 126803], [8, 1, 0, 17068]]
    assert sha(encode(data)) == ttft_policy.WAKE_COST_SHA == profile_watch.WAKE_COST_SHA
    screen = {"wake_costs": data, "rows": []}
    plan = {"stripe": 32, "packed": 1, "burst": 0}
    cost = ttft_policy._wake_penalty(screen, plan)
    assert cost > ttft_policy._wake_penalty(screen, dict(plan, stripe=8)) > 0
    assert ttft_policy._wake_penalty(screen, dict(plan, burst=1)) == 0
    screen["rows"].append({"plan": plan, "error": "failed"})
    assert ttft_policy._wake_penalty(screen, plan) == cost
    screen["rows"].append({"plan": plan, "sample": {}})
    assert ttft_policy._wake_penalty(screen, plan) == cost / 2


def test_untrusted_or_swapped_prior_results_cannot_enable_wake():
    a, b = profile_trial.WAVES.read_bytes(), profile_trial.SERVICE.read_bytes()
    for x, y in ((a[:-1], b), (a, b[:-1]), (b, a)):
        with pytest.raises(ValueError, match="history"):
            profile_trial.wake_advice(x, y)


@pytest.mark.parametrize("candidate", [True, False])
def test_control_and_unspecialized_worker_never_inherit_experiment(monkeypatch, candidate):
    monkeypatch.setenv("IRONMULE_PROFILE_WAKE", profile_trial.FIFO_WAKE)
    assert "IRONMULE_PROFILE_WAKE" not in trial_worker._environment(candidate)


def test_no_local_requalification_during_cooldown(tmp_path, monkeypatch):
    folder = tmp_path / "screening"
    folder.mkdir()
    (folder / "panel.zip").write_bytes(b"test")
    (folder / "panel.json").write_bytes(b"new")
    monkeypatch.setattr(profile_trial, "BUILD", sha(b"new"))
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", profile_trial.SHORT_WAVE)
    monkeypatch.setenv("IRONMULE_PROFILE_WAKE", profile_trial.FIFO_WAKE)
    monkeypatch.setattr(profile_trial.time, "time_ns", lambda: profile_trial.WAKE_AFTER_NS - 1)
    args = SimpleNamespace(action="learn", state=tmp_path / "state")
    with pytest.raises(ValueError, match="premature"):
        profile_trial.bind(args, {"runtime": {}, "hardware": {}}, sha(b"test"))


@pytest.fixture(scope="module")
def _cases():
    return {}


@pytest.fixture
def study(archive, _cases):  # noqa: F811
    if not _cases:
        _cases["source"] = _trial(archive, wake_costs=_costs())
    data = deepcopy(_cases["source"])

    def add_joins(*, copy=True, mixed=True, order=0):
        arm = _candidate(data, order)
        waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
        for state in [arm["before"], *(w["worker"] for w in waves), arm["after"]]:
            trace = state["arrivals"]
            for i, row in enumerate(trace["events"], start=trace["groups"] - len(trace["events"])):
                count = int((copy and i == 3) or (mixed and i == 15))
                if i in (3, 15) and not row["streamed"]:
                    row.update(depth=row["depth"] - 1, streamed=1, first_us=250)
                width = row["depth"] + row["drained"]
                row["wake"] = (None if width == 16 else {"sent_us": 100, "frame_us": 1000,
                                                             "joins": [[900, 1]] if count else []})
    add_joins()
    add_joins(order=1)
    return data, add_joins


def test_paid_replay_needs_real_joins_in_both_load_classes_and_orders(study):
    data, _ = study
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "passed", verdict
    for period in verdict["rounds"]:
        assert period["wake_joins"] == [0, 0, 1] + [0] * 11 + [1, 0]


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("label", ["copy", "mixed"])
def test_wake_guard_vetoes_unused_signal_even_with_perfect_answers(study, order, label):
    data, rewrite = study
    rewrite(**{label: False}, order=order)
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "veto", verdict
    assert any("no FIFO wake" in r for r in verdict["reasons"])


@pytest.mark.parametrize("receipts", profile_trial.PREVIOUS_SHORT)
def test_prior_isolated_panels_cannot_reopen_wake_trial(study, receipts):
    data, _ = study
    scope = data["scope"]
    proof = scope["runtime"]["profile_mmq"]
    proof["panel"] = receipts
    with pytest.raises(ValueError):
        profile_trial.validate(proof, scope["hardware"], short=True, wake=True)
    with pytest.raises(ValueError):
        profile_watch.assigned(scope)


@pytest.mark.parametrize("key", ["scope", "champion", "screen"])
def test_modified_feedback_cannot_pass_replay(study, key):
    data, _ = study
    owner = data[key]
    owner.get("runtime", owner)["wake_costs"][0][-1] += 1
    assert paired_watch.judge(data)["status"] != "passed"


def test_only_the_child_strategy_gets_the_hook_with_real_worker_overrides(study, monkeypatch, tmp_path):
    from contextlib import contextmanager

    from ironmule_product import queue_arrivals
    from lab.portable_gpu import generation_build

    data, _ = study
    monkeypatch.setenv("IRONMULE_PROFILE_WAKE", profile_trial.FIFO_WAKE)
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", profile_trial.SHORT_WAVE)
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setattr(generation_build, "_destination", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    for key, candidate in (("champion", False), ("champion", True), ("scope", False), ("scope", True)):
        scope = data[key]
        active = key == "scope" and candidate
        native = {k: scope["binary"][v] for k, v in generation_build.NATIVE.items()}

        @contextmanager
        def start(*args, candidate, timeout, overrides, expected=active):
            env = trial_worker._environment(candidate)
            with monkeypatch.context() as patch:
                for k, v in overrides.items():
                    if v is None:
                        env.pop(k, None)
                    else:
                        env[k] = v
                patch.setattr(queue_arrivals.os, "environ", env)
                assert ("IRONMULE_PROFILE_WAKE" in env) is expected
                assert queue_arrivals.recording().wake_enabled is expected
                yield "local"

        def snapshot(url, expected=active, arm=scope, projection=native):
            return {"native": projection, **({"strategy": arm["strategy"]} if expected else {})}

        monkeypatch.setattr(trial_worker, "worker", start)
        monkeypatch.setattr(trial_worker, "snapshot", snapshot)
        with generation_build.worker(tmp_path, scope, None, tmp_path, candidate=candidate, timeout=1):
            pass
