"""One private admission protocol per locally compiled successor, with no inherited switch."""

from contextlib import contextmanager

import pytest
from test_dual_policy import _setup, _start

from ironmule import arrival_policy, evolution
from lab.portable_gpu import generation_build, generations


def _setup_odd():
    champion, history = _setup()
    champion["runtime"].update(parity_dispatch=arrival_policy.PARITY)
    s = _start(champion, history)
    plan = dict(s["baseline"], layout=s["layout"], gather_map=[0]*8, gather=0, burst=1)
    evolution.validate(plan)
    return champion, plan


@pytest.mark.parametrize("wait", [0, 2, 4])
def test_parity_binding_follows_active_plan_without_polluting_controls(monkeypatch, tmp_path, wait):
    champion, plan = _setup_odd()
    plan["gather_map"][7] = plan["gather"] = wait
    monkeypatch.setenv("IRONMULE_MOE_PARITY", "inherited")
    launch_env = {}
    binary = {name: "e"*64 for name in generation_build.NATIVE.values()}
    native = {k: binary[v] for k, v in generation_build.NATIVE.items()}
    monkeypatch.setattr(generation_build, "_verified", lambda path, binary: tmp_path)
    snapshot = {"native": native}
    trial = generation_build.trial_worker

    @contextmanager
    def launch(*args, candidate, overrides, **kwargs):
        env = trial._environment(candidate)
        assert "IRONMULE_MOE_PARITY" not in env
        launch_env.clear()
        launch_env.update({k: v for k, v in overrides.items() if v is not None})
        yield "loopback-fixture"

    monkeypatch.setattr(trial, "worker", launch)
    monkeypatch.setattr(trial, "snapshot", lambda _: snapshot)
    for loaded, candidate in [(False, False), (False, True), (True, True), (False, True)]:
        scope = dict(champion, binary=binary)
        if loaded:
            scope["strategy"] = snapshot["strategy"] = plan
        else:
            snapshot.pop("strategy", None)
        with generation_build.worker(tmp_path, scope, tmp_path, tmp_path, candidate=candidate, timeout=1):
            assert launch_env.get("IRONMULE_MOE_PARITY") == (arrival_policy.PARITY if loaded and wait == 0 else None)
            assert ("IRONMULE_MOE_DUAL" in launch_env) is loaded
            assert ("IRONMULE_MOE_PAIR" in launch_env) is candidate


@pytest.mark.parametrize("key", ["stream_dispatch", "dual_dispatch", "prefill_rendezvous",
                                 "mixed_cuda", "parity_dispatch"])
def test_profile_cannot_be_partially_rebound(key):
    champion, plan = _setup_odd()
    assert arrival_policy.parity_dispatch(champion, plan)
    champion["runtime"][key] = True
    with pytest.raises(ValueError):
        arrival_policy.parity_dispatch(champion, plan)


def test_current_source_binding_explicitly_opts_in(monkeypatch):
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.setattr(generations.cuda_dream, "_scope", lambda _: {"runtime": {"group_equal_prompts": True}})
    champion, plan = _setup_odd()
    scope = generations.binding(None)
    assert arrival_policy.parity_dispatch(scope, plan)
    del champion["runtime"]["parity_dispatch"]
    assert not arrival_policy.parity_dispatch(champion, plan)
    assert not arrival_policy.parity_dispatch(scope, None)
