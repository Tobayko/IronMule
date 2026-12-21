"""Offline v17 strategy marker and isolated subprocess environment checks."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ironmule import mixed_policy, moe_codegen, wave_policy
from ironmule_product import ggml_bridge
from lab.portable_gpu import generation_build, strategy_search, trial_worker


@pytest.fixture
def odd_plan():
    return {
        "tile": 0, "stripe": 0, "rows": 2, "graph": 0, "packed": 0, "ordered": 0,
        "burst": 1, "triple": 0, "gather": 0, "gather_map": [0] * 8,
        "stripe_map": [16, 0, 16], "odd_triple": 1,
        "layout": {
            "bits": [0, 1, 2], "dual": True, "short_bits": [0, 1, 4],
            "parent": "96d391e7610aa7bdd57cc1cf05001af4b669f630f96b277043217382906bb289",
            "routing": "0785f416a9752e9129659aad01b09e388fac7f200ca6b88b3ae733db7ef5fb94",
            "sha256": "c8e3bb524b1a5e4c456e09df12e38258b7c685db79d6351ad0fb70236dfd565c",
        },
    }


@pytest.mark.parametrize("change", [
    {"odd_triple": True}, {"odd_triple": 0}, {"odd_triple": "1"}, {"triple": 1},
    {"short": 3}, {"lead": 3}, {"join": 1}, {"cohort": 7}, {"bins": 1},
])
def test_odd_strategy_is_strict_and_exclusive(odd_plan, change):
    assert moe_codegen._plan(odd_plan) == odd_plan
    with pytest.raises(ValueError):
        moe_codegen._plan({**odd_plan, **change})


def test_odd_strategy_requires_short_dual_layout(odd_plan):
    layout = odd_plan["layout"]
    for change in ({"dual": False}, {"short_bits": None}):
        with pytest.raises(ValueError):
            moe_codegen._plan({**odd_plan, "layout": {**layout, **change}})


def test_native_marker_env_and_engine_must_agree(monkeypatch, odd_plan):
    marker_plan = dict(odd_plan)
    image = SimpleNamespace(ironmule_strategy_json=lambda: json.dumps(marker_plan).encode())
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (image, True))
    for flag in ("graph", "packed", "ordered", "burst", "triple", "gather"):
        key = "GGML_CUDA_GRAPH_OPT" if flag == "graph" else "IRONMULE_MOE_" + flag.upper()
        monkeypatch.setenv(key, str(odd_plan[flag]))
    for flag in ("SHORT", "LEAD", "JOIN", "COHORT"):
        monkeypatch.delenv("IRONMULE_MOE_" + flag, raising=False)
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    assert ggml_bridge._native_strategy(SimpleNamespace(_moe_odd=True)) == odd_plan
    with pytest.raises(ValueError, match="odd triple"):
        ggml_bridge._native_strategy(SimpleNamespace(_moe_odd=False))
    monkeypatch.delenv("IRONMULE_MOE_ODD")
    with pytest.raises(ValueError, match="flags differ"):
        ggml_bridge._native_strategy(SimpleNamespace(_moe_odd=True))
    del marker_plan["odd_triple"]
    assert ggml_bridge._native_strategy(SimpleNamespace()) == marker_plan
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    with pytest.raises(ValueError, match="flags differ"):
        ggml_bridge._native_strategy(SimpleNamespace(_moe_odd=True))


def test_probe_sets_odd_only_for_explicit_frozen_assignment(tmp_path, monkeypatch, odd_plan):
    frozen = {"libggml-cuda.so": "a" * 64}
    scope = {"runtime": {"odd_dispatch": "odd-triple-v1", "stagger_prefix": 7}}
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, state=tmp_path, timeout=1, model=tmp_path)
    monkeypatch.setattr(generation_build, "_destination", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setattr(wave_policy, "odd_enabled", lambda s, plan: s == scope and plan == odd_plan)
    monkeypatch.setenv("IRONMULE_MOE_ODD", "parent-value")
    assert "IRONMULE_MOE_ODD" not in trial_worker._environment(True)

    class Captured(Exception):
        pass

    seen = []

    def launch(*args, env, **kwargs):
        seen.append(env.get("IRONMULE_MOE_ODD"))
        raise Captured

    monkeypatch.setattr(strategy_search.subprocess, "Popen", launch)
    options = {"frozen": frozen, "mixed": mixed_policy.VERSION, "stagger": 7}
    for change in ({"frozen": None}, {"scope": None}, {"mixed": None}, {"stagger": None}, {"stagger": 6}):
        with pytest.raises(ValueError, match="unbound odd triple"):
            strategy_search._probe(args, tmp_path, odd_plan, "bad", **{**options, "scope": scope, **change})
    with pytest.raises(Captured):
        strategy_search._probe(args, tmp_path, odd_plan, "odd", **options, scope=scope)
    paired = {key: value for key, value in odd_plan.items() if key != "odd_triple"}
    with pytest.raises(Captured):
        strategy_search._probe(args, tmp_path, paired, "paired", **options)
    assert seen == ["1", None]


def test_worker_applies_odd_after_scope_validation_only(tmp_path, monkeypatch, odd_plan):
    binary = {name: "a" * 64 for name in generation_build.NATIVE.values()}
    native = {key: binary[name] for key, name in generation_build.NATIVE.items()}
    scope = {"runtime": {"group_equal_prompts": True}, "binary": binary, "strategy": odd_plan}
    monkeypatch.setattr(generation_build, "_destination", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setattr(wave_policy, "stagger_enabled", lambda *_: False)
    monkeypatch.setattr(wave_policy, "load_enabled", lambda *_: False)
    for name in ("parity_dispatch", "partial_threshold", "early_dispatch", "dual_dispatch",
                 "native_first", "enabled"):
        monkeypatch.setattr(generation_build.arrival_policy, name, lambda *_: False)
    seen = []

    def eligible(scope, plan):
        if plan is not None and "odd_triple" in plan and scope["runtime"].get("odd_dispatch") != wave_policy.ODD:
            raise ValueError("unbound odd trial")
        return plan is not None and "odd_triple" in plan

    monkeypatch.setattr(wave_policy, "odd_enabled", eligible)

    @contextmanager
    def capture(*args, candidate, timeout, overrides):
        seen.append(overrides.get("IRONMULE_MOE_ODD"))
        yield {"native": native, **({"strategy": odd_plan} if candidate else {})}

    monkeypatch.setattr(trial_worker, "worker", capture)
    monkeypatch.setattr(trial_worker, "snapshot", lambda value: value)
    options = {"timeout": 1}
    with (
        pytest.raises(ValueError, match="unbound odd trial"),
        generation_build.worker(tmp_path, scope, tmp_path, tmp_path, candidate=True, **options),
    ):
        pytest.fail("unvalidated worker")
    scope["runtime"]["odd_dispatch"] = wave_policy.ODD
    for candidate in (False, True):
        with generation_build.worker(tmp_path, scope, tmp_path, tmp_path, candidate=candidate, **options):
            pass
    assert seen == [None, "1"]
