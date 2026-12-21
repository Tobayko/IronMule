"""Simulated nominations. Only the real local qualification can replace a parent."""
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_wave_policy import BINARY

from ironmule import evolution, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import generations

ADVICE = {"source": "a" * 64, "loads": {"8": {"stripe": 32, "burst": 1, "packed": 0}}}
FAILURES = {"source": ADVICE["source"], "split": 7, "mismatches": 12}


def _run(fault=None):
    champion, history = _scope()
    champion["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                               stagger_prefix=7, stagger_feedback=deepcopy(FAILURES))
    screen = _start(champion, history)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30 and "cohort" not in plan
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        panel = sample["mixed"]
        trial = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            trial.update(moves=1, first_ms=[190.] * 16)
        if plan.get("stripe_map") == [0, 0, 32]:
            sample["decode"][:8] = [6.] * 8
            trial.update(first_ms=[40.] * 16, elapsed=155.)
            if seen[key]:
                if fault == "output":
                    trial["digest"] = "9" * 64
                if fault == "fixed":
                    panel["split_digests"][1] = "4" * 64
                if fault == "throughput":
                    sample["decode"][:8] = [10.] * 8
                if fault == "slow":
                    trial.update(first_ms=[300.] * 16, elapsed=350.)
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


def test_replayable_isolated_launch_replaces_rejected_pairing_but_keeps_both_controls():
    champion, history, screen, winner = _run()
    assert winner["stripe_map"] == [0, 0, 32]
    assert screen["rows"][0]["plan"] == screen["rows"][13]["plan"] == screen["baseline"]
    for packed in (0, 1):
        assert sum(r["plan"].get("burst") == 0 and "layout" in r["plan"]
                   and r["plan"]["packed"] == packed for r in screen["rows"]) == 2
    with pytest.raises(ValueError):
        wave_policy.stagger_enabled(champion, dict(winner, cohort=7))
    tampered = deepcopy(screen)
    tampered["wave"]["stagger_feedback"]["mismatches"] = 8
    with pytest.raises(ValueError):
        evolution.validate_screen(tampered, winner, champion, history=history)
    screen["rows"] = [r for r in screen["rows"] if r["plan"] != winner]
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, champion, history=history)


@pytest.mark.parametrize("fault", ["output", "fixed", "throughput", "slow"])
def test_failed_second_repeat_cannot_replace_anchor(fault):
    assert _run(fault)[-1]["stripe_map"] != [0, 0, 32]


def test_local_proof_overrides_old_stripe_and_preserves_every_other_column():
    old = {"stripe": 0, "stripe_map": [8, 0, 16]}

    def samples(a, b):
        return [{"decode": [n] * 6} for n in (a, b)]

    controls = [{"plan": old, "sample": s} for s in samples(11., 10.)]
    pairs = {8: samples(9., 9.), 16: samples(6., 6.), 32: samples(8., 9.91)}
    pick = wave_policy.supported_map
    assert pick(pairs, controls, ADVICE, []) == [8, 0, 8]
    assert pick(pairs, controls, ADVICE, [[8, 0, 8]]) is None
    pairs[32] = samples(9.8, 9.85)
    assert pick(pairs, controls, ADVICE, []) == [8, 0, 32]
    pairs[32].pop()
    assert pick(pairs, controls, ADVICE, []) == [8, 0, 8]
    assert pick(pairs, controls, {"loads": {}}, []) is None
    assert old["stripe_map"] == [8, 0, 16]


@pytest.mark.parametrize("bad", [{"source": "b" * 64}, {"mismatches": 4}, {"mismatches": 8.},
                                 {"split": 6}, {"split": True}, {"promote": True}])
def test_mismatched_feedback_cannot_change_planning(bad):
    with pytest.raises(ValueError):
        wave_policy.check_stagger_feedback({**FAILURES, **bad}, 7, ADVICE)


def test_runtime_pins_restriction_to_both_settings(monkeypatch):
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.setenv("IRONMULE_LOAD_ADVICE", encode(ADVICE).decode())
    monkeypatch.setenv("IRONMULE_STAGGER_PREFIX", "7")
    monkeypatch.setenv("IRONMULE_STAGGER_FEEDBACK", encode(FAILURES).decode())
    with patch.object(generations.cuda_dream, "_scope", side_effect=lambda _: {"runtime": {"group_equal_prompts": True}}):
        runtime = generations.binding(None)["runtime"]
        assert runtime["stagger_feedback"] == FAILURES and runtime["stagger_dispatch"] == wave_policy.STAGGER_RETRY
        for bad in ("null", "x" * 513, '{"split":7,"split":7}', "{}"):
            monkeypatch.setenv("IRONMULE_STAGGER_FEEDBACK", bad)
            with pytest.raises(ValueError):
                generations.binding(None)
        monkeypatch.setenv("IRONMULE_STAGGER_FEEDBACK", encode(FAILURES).decode())
        monkeypatch.delenv("IRONMULE_STAGGER_PREFIX")
        with pytest.raises(ValueError):
            generations.binding(None)
