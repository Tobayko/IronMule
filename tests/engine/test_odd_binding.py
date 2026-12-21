"""Attest the new prefill path separately from earlier odd FIFO admission."""
from copy import deepcopy

import pytest
from test_tail_binding import (
    TAIL,
    binding,  # noqa: F401
)

from ironmule import load_memory, wave_policy
from ironmule._experience_store import encode


def test_selective_cold_triples_are_eligible_only_on_the_verified_scope(binding, monkeypatch):  # noqa: F811
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(TAIL).decode())
    monkeypatch.setenv("IRONMULE_ODD_DISPATCH", wave_policy.ODD)
    with pytest.raises(ValueError):
        binding(None)
    monkeypatch.setenv("IRONMULE_EARLY_DISPATCH", wave_policy.EARLY)
    scope = binding(None)
    plan = {"layout": {"dual": True, "short_bits": [0, 1, 3]}, "burst": 1, "stripe": 0,
            "stripe_map": [8, 16, 32], "gather": 0, "gather_map": [0] * 8, "triple": 0}
    assert not wave_policy.odd_enabled(scope, plan)
    assert not wave_policy.odd_enabled(scope, None)
    odd = dict(plan, odd_triple=1)
    assert wave_policy.odd_enabled(scope, odd)
    assert wave_policy.odd_enabled(scope, dict(odd, burst=0))
    for k in ("short", "lead", "bins", "cohort", "join", "triple"):
        with pytest.raises(ValueError):
            wave_policy.odd_enabled(scope, dict(odd, **{k: 1}))
    for bad in (True, 1., "1", None, 2, 0):
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled(scope, dict(plan, odd_triple=bad))
    for k in ("odd_dispatch", "early_dispatch", "tail_advice", "partial_dispatch", "stagger_feedback"):
        stale = deepcopy(scope)
        del stale["runtime"][k]
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled(stale, odd)
    for k, v in (("odd_advice", {}), ("odd_dispatch", "other"), ("stagger_prefix", 6)):
        with pytest.raises(ValueError):
            wave_policy.odd_enabled({"runtime": dict(scope["runtime"], **{k: v})}, None)


def _order(count):
    candidate = {load: {"short_triples": 0, "short_quads": 0, "long_triples": 0, "early_count": 0}
                 for load in (*load_memory.LOADS, "aggregate")}
    candidate["quality"].update(odd_triple_enabled=True, odd_triples_by_wave=[count, 0],
                                prefill_pairs_by_wave=[5, 0], short_triples=count, grouped=10 + 3 * count, prefill_pairs=5,
                                partial_count=0, short_mmq_calls_by_wave=[(11-3*count)*39, 78])
    return {"arrivals": {"B": candidate}}


def test_memory_keeps_earlier_vetoes_and_requires_real_use_across_the_two_measured_orders():
    labels = ["inactive partial stream dispatch across both orders",
              "inactive early stream dispatch across both orders",
              "inactive odd triple dispatch across both orders"]
    data = {"orders": [_order(0), _order(0)], "reasons": labels, "qualified": False}
    assert not load_memory._early_status(data, True, odd=True)
    for wrong in (labels[:2], labels[1:], labels[::-1], []):
        with pytest.raises(ValueError):
            load_memory._early_status(dict(data, reasons=wrong, qualified=not wrong), True, odd=True)
    data = {"orders": [_order(1), _order(0)], "reasons": [], "qualified": True}
    assert load_memory._early_status(data, False, odd=True)
    with pytest.raises(ValueError):
        load_memory._early_status(data, False, odd=False)
    for key, bad in (("short_triples", True), ("grouped", 14), ("prefill_pairs", 6), ("short_quads", 1),
                     ("odd_triple_enabled", 1), ("odd_triples_by_wave", [0, 1]), ("prefill_pairs_by_wave", [4, 1]),
                     ("short_mmq_calls_by_wave", [311, 78]), ("short_mmq_calls_by_wave", [320, 81])):
        fake = deepcopy(data)
        fake["orders"][0]["arrivals"]["B"]["quality"][key] = bad
        with pytest.raises(ValueError):
            load_memory._early_status(fake, False, odd=True)
    data["orders"][1]["arrivals"]["B"]["4"]["short_triples"] = 1
    with pytest.raises(ValueError):
        load_memory._early_status(data, False, odd=True)


def test_perplexity_gate_stock_child_cannot_inherit_the_selective_trial(monkeypatch, tmp_path):
    import json
    import subprocess

    from test_ggml_engine import _fake_gate_children

    from ironmule import ggml_engine

    _fake_gate_children(monkeypatch, [2.001] * 16)
    for name in ("MOE_ODD", "GGML_PREFILL_BATCH", "GGML_REDUCTION_TRIAL"):
        monkeypatch.setenv("IRONMULE_" + name, "1")
    monkeypatch.setattr(ggml_engine, "gpu_layers", lambda: 0)
    run = subprocess.run
    observed = []

    def inspect(command, **kw):
        if command[2] == ggml_engine.GATE_CANDIDATE:
            stock = json.loads(kw["input"])["reference"]
            observed.append(stock)
            env = kw["env"]
            assert env["IRONMULE_GGML_PREFILL_BATCH"] == ("0" if stock else "1")
            assert env.get("IRONMULE_MOE_ODD") == (None if stock else "1")
        return run(command, **kw)

    monkeypatch.setattr(subprocess, "run", inspect)
    ggml_engine.gate(str(tmp_path), str(tmp_path / "model.gguf"), cache=tmp_path / "cache")
    assert observed[0] and not any(observed[1:]) and len(observed) > 1
