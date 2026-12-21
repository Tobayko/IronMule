"""CPU-only binding and replay checks for mixed-tail search advice."""

from copy import deepcopy

import pytest
from test_partial_search import HISTORY
from test_stagger_retry import ADVICE, FAILURES

from ironmule import arrival_policy, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import generations

TAIL = {"source": "11a9cf5df4054bf0404b8692358e5c926635b67cfb038aeb73cafdb368722ee4",
        "mixed_orders": 2, "four_orders": 1, "split": 7}


@pytest.fixture
def binding(monkeypatch):
    # Keep real binding and policy validation. Only replace GPU and model identity.
    monkeypatch.setattr(generations.cuda_dream, "_scope", lambda _: {"runtime": {"group_equal_prompts": True}})
    for key in ("BURST_COUNTERPROBE", "JOIN_ADVICE", "TAIL_ADVICE"):
        monkeypatch.delenv("IRONMULE_" + key, raising=False)
    for key, value in (("LOAD_ADVICE", ADVICE), ("STAGGER_PREFIX", 7),
                       ("STAGGER_FEEDBACK", FAILURES), ("PARTIAL_ADVICE", HISTORY)):
        monkeypatch.setenv("IRONMULE_" + key, encode(value).decode())
    return generations.binding


@pytest.mark.parametrize("orders", [1, 2])
def test_tail_adds_only_search_advice_and_preserves_partial_dispatch(binding, monkeypatch, orders):
    previous = binding(None)
    assert wave_policy.stagger_enabled(previous, None)
    advice = dict(TAIL, four_orders=orders)
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(advice).decode())
    current = binding(None)
    assert current["runtime"] == dict(previous["runtime"], tail_dispatch="late-first-v1", tail_advice=advice)
    assert wave_policy.stagger_enabled(current, None)
    assert arrival_policy.partial_threshold(current, None) == 0
    plan = {"layout": {"dual": True, "short_bits": [0, 1, 3]}, "burst": 1, "stripe": 0,
            "stripe_map": [8, 16, 32], "gather": 0, "gather_map": [0] * 8}
    for scope in (current, previous):
        assert arrival_policy.partial_threshold(scope, plan) == HISTORY["threshold"]
        assert arrival_policy.partial_threshold(scope, dict(plan, burst=0)) == 0
    monkeypatch.delenv("IRONMULE_TAIL_ADVICE")
    assert binding(None) == previous


@pytest.mark.parametrize("bad", [
    {"source": ADVICE["source"]}, {"source": HISTORY["source"]}, {"source": "A" * 64}, {"source": 0},
    {"mixed_orders": 1}, {"mixed_orders": 3}, {"mixed_orders": 2.0},
    {"four_orders": 0}, {"four_orders": 3}, {"four_orders": True}, {"four_orders": 1.0},
    {"split": 6}, {"split": 7.0}, {"activate": True},
])
def test_replay_and_new_binding_reject_the_same_forged_advice(binding, monkeypatch, bad):
    scope = binding(None)
    forged = {**TAIL, **bad}
    scope["runtime"].update(tail_dispatch=wave_policy.TAIL, tail_advice=forged)
    with pytest.raises(ValueError, match="mixed tail"):
        wave_policy.stagger_enabled(scope, None)
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(forged).decode())
    with pytest.raises(ValueError, match="mixed tail"):
        binding(None)


def test_neither_runtime_marker_nor_earlier_evidence_may_be_dropped_or_substituted(binding, monkeypatch):
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(TAIL).decode())
    scope = binding(None)
    for key in ("tail_dispatch", "tail_advice", "partial_dispatch", "partial_advice", "stagger_feedback",
                "stagger_dispatch", "stagger_prefix", "load_advice", "load_dispatch", "parity_dispatch"):
        damaged = deepcopy(scope)
        del damaged["runtime"][key]
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled(damaged, None)
    for change in ({"tail_dispatch": "late-first-v2"}, {"partial_dispatch": None},
                   {"join_dispatch": wave_policy.JOIN}, {"join_advice": {}}):
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled({"runtime": {**scope["runtime"], **change}}, None)
    with pytest.raises(ValueError):
        wave_policy.stagger_enabled({"runtime": {"tail_dispatch": wave_policy.TAIL}}, None)
    monkeypatch.delenv("IRONMULE_PARTIAL_ADVICE")
    with pytest.raises(ValueError, match="unbound or oversized mixed tail advice"):
        binding(None)


def test_tail_json_is_bounded_and_duplicate_keys_never_override_counts(binding, monkeypatch):
    valid = encode(TAIL).decode()
    duplicate = '{"mixed_orders":1,' + valid[1:]
    for raw in ("", "null", "[]", "{}", duplicate, valid.ljust(513)):
        monkeypatch.setenv("IRONMULE_TAIL_ADVICE", raw)
        with pytest.raises(ValueError):
            binding(None)
