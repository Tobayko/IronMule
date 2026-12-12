"""Adversarial admission campaigns with synthetic timings and the real file-backed controller."""
from dataclasses import replace
import json
import math
import os
import random
import time
from types import SimpleNamespace

import pytest

from ironmule import admission_policy as policy
from ironmule import compare_learning as core
from tests.engine.test_compare_learning import args, measured, own


def test_search_exhausts_only_distinct_feasible_cold_splits():
    """Compare the bandit to a simple enumeration of how many requests can start together."""
    rng = random.Random(20261211)
    for count in (5, 8, 17, 32, 64):
        for slots in (1, 4, count // 2, count):
            for mode in ("cpu", "shared", "packed"):
                sizes = sorted(rng.choice((16, 32, 64, 128, 256, 444)) for _ in range(count))
                binding = dict(provider="cuda" if mode == "packed" else "cpu", pack=mode == "packed",
                               shared=mode == "shared", seq_ctx=512, batch_cap=8192, ubatch=1024, cap=slots)
                capacity = 8192 if mode == "packed" else 512
                eligible = set()
                for n in range(1, slots):
                    cut = sum(sizes[:n])
                    if cut < capacity and (mode == "shared" or cut + sizes[n] <= capacity):
                        eligible.add(cut)
                history = []
                for i in range(min(policy.MAX_TRIALS, len(eligible))):
                    action = policy.propose(sizes, 0, binding, history)
                    assert action is not None and action["budget"] in eligible
                    eligible.remove(action["budget"])
                    assert action["observations"] == i
                    history.append(dict(selection={"prompt_lengths": sizes}, incumbent_budget=0,
                                        candidate_budget=action["budget"], reasons=["quality"]))
                assert policy.propose(sizes, 0, binding, history) is None


def _win(*args):
    return 0, json.dumps(measured(*args))


def test_one_corrupt_arm_in_any_round_disqualifies_the_whole_campaign():
    cases = [("correct", True), ("requests", 4.0), ("execution_shape", "0" * 63),
             ("output_digest", "z" * 64), ("median_ttft_ms", math.nan), ("median_ttft_ms", 13),
             ("p95_ttft_ms", math.inf), ("tokens_per_second", 0), ("tokens_per_second", 10 ** 400),
             ("budget_applied", -1), ("budget_applied", 2)]
    for arm in ("incumbent", "candidate"):
        for rep in range(4):
            for key, bad in cases:
                pairs = measured({"incumbent": 0, "candidate": 32}, None, None)
                pairs[rep][arm][key] = bad
                assert core.rejections(pairs) == ["invalid_measurement"], (arm, rep, key, bad)


def test_a_second_worker_cannot_overlap_the_same_trial_or_overwrite_its_decision(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    attempts = []

    def competing_worker(*a):
        attempts.append(core.respond(own(first=10), **cfg))
        assert not core.read_rules(tmp_path, cfg["binding"])
        return _win(*a)

    monkeypatch.setattr(core, "_run_child", competing_worker)
    result = core.respond(own(), **cfg)
    assert len(attempts) == 1 and attempts[0]["reason"] == "another local trial is running"
    assert core.read_rules(tmp_path, cfg["binding"]) == {result["workload_key"]: 32}


def test_expired_result_cannot_qualify_even_if_the_child_finished_normally(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    clock = SimpleNamespace(now=cfg["deadline"] - 1)
    monkeypatch.setattr(core, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def expired(*a):
        clock.now = cfg["deadline"]
        return _win(*a)

    monkeypatch.setattr(core, "_run_child", expired)
    assert core.respond(own(), **cfg)["reason"] == "local trial budget exhausted"
    assert not list(tmp_path.rglob("workload-*.json"))


@pytest.mark.parametrize("defect", ["wrong_cut", "wrong_width", "wrong_proposal", "single_sample"])
def test_a_valid_checksum_cannot_make_an_inconsistent_winning_trial_usable(tmp_path, monkeypatch, defect):
    cfg = args(tmp_path)
    monkeypatch.setattr(core, "_run_child", _win)
    result = core.respond(own(), **cfg)
    path, = tmp_path.rglob("workload-*.json")
    record = json.loads(path.read_text())
    trial = record["trials"][result["source_sha256"]]
    if defect == "wrong_cut":
        trial["candidate_budget"] = trial["proposal"]["budget"] = 33  # no prompt ends here
    elif defect == "wrong_width":
        trial["selection"]["concurrency"] = 3  # four per arm
    elif defect == "wrong_proposal":
        trial["proposal"]["budget"] = 64
    else:
        trial["selection"]["samples"] = 1  # no recurrence
    # Exercise semantic validation independently of file corruption or receipt mismatches.
    del trial["receipt"]
    trial["receipt"] = core.digest([cfg["binding"], trial])
    core._save_record(path, record)
    assert not core.read_rules(tmp_path, cfg["binding"])
    assert core.respond(own(first=10), **cfg)["reason"] == "invalid local admission history"


def test_invalid_or_repeated_observations_cannot_fake_three_slow_batches(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    monkeypatch.setattr(core, "_run_child", _win)
    winner = core.respond(own(), **cfg)
    rules = core.read_rules(tmp_path, cfg["binding"])
    row = replace(own(first=10)[0], tokens_per_second=8, applied_budget=winner["candidate_budget"])
    for third in (row, replace(row, sample_id=12, ttft_p95_ms=math.nan),
                  replace(row, sample_id=12, tokens_per_second=-1)):
        observations = [row, replace(row, sample_id=11), third]
        assert core.withdraw_drifted(tmp_path, cfg["binding"], rules, observations) == []
    assert core.read_rules(tmp_path, cfg["binding"]) == rules


def test_rollback_uses_latest_applied_batches_per_workload_across_restart(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    monkeypatch.setattr(core, "_run_child", _win)
    a = core.respond(own(), **cfg)
    b = core.respond(own(first=4, lengths=(96,) * 4), **cfg)
    rules = core.read_rules(tmp_path, cfg["binding"])
    assert rules == {a["workload_key"]: 32, b["workload_key"]: 96}
    slow = replace(own(first=10)[0], tokens_per_second=8, applied_budget=32)
    rows = [replace(slow, sample_id=i) for i in range(10, 13)]
    # The latest applied batch recovered exactly to both thresholds. Arrival order is irrelevant.
    recovered = replace(slow, sample_id=13, tokens_per_second=9, ttft_p95_ms=50)
    assert not core.withdraw_drifted(tmp_path, cfg["binding"], rules, [recovered, *rows])
    rows.append(recovered)
    for i in (14, 17, 20):
        rows.extend([replace(slow, sample_id=i), replace(slow, sample_id=i + 1, applied_budget=0),
                     replace(recovered, sample_id=i + 2, prompt_lengths=(96,) * 4, applied_budget=96)])
    assert core.withdraw_drifted(tmp_path, cfg["binding"], rules, rows) == [a["workload_key"]]
    assert core.read_rules(tmp_path, cfg["binding"]) == {b["workload_key"]: 96}


@pytest.mark.integration
def test_native_cpu_exhausts_search_without_accepting_random_answers(tmp_path, monkeypatch):
    """Use the same random two-layer Llama fixture as the HTTP stress test."""
    model = os.environ.get("IRONMULE_STRESS_GGUF")
    if not model:
        pytest.skip("set IRONMULE_STRESS_GGUF to the fixture from python -m lab.sv.tiny_gguf")
    from ironmule import ggml_engine as ge

    monkeypatch.setattr(ge, "GPU_LAYERS", "0")
    monkeypatch.setenv("IRONMULE_GGML_GPU_LAYERS", "0")
    monkeypatch.setenv("IRONMULE_GGML_THREADS", "1")
    monkeypatch.setattr(core, "secrets", SimpleNamespace(randbits=random.Random(20261211).getrandbits))
    engine = ge.GgmlEngine(model, seq_ctx=1024, seqs=16, threads=1)
    try:
        binding = core.engine_binding(engine, ge.file_sha256(model))
        assert binding["provider"] == "cpu"
        rows, budgets = [], set()
        engine.admission_observer = lambda *a: rows.append(core.Observation(*a))
        for wave in range(policy.MAX_TRIALS + 2):
            engine.run([ge.Job(engine.tokenize("a" * 50 + f"{i:02}"), 6) for i in range(16)])
            if not wave:
                continue  # selection requires two completed cohorts
            result = core.respond(rows, binding=binding, gguf=model, state=tmp_path,
                                  pilot_costs=dict(engine.pilot.costs) if engine.pilot else None,
                                  deadline=time.monotonic() + 30)
            if wave > policy.MAX_TRIALS:
                assert result["status"] == "deferred"
                assert result["reason"] == "candidate budgets already measured for this workload"
                break
            assert result["status"] == "retained_incumbent" and "quality" in result["reasons"]
            assert result["proposal"]["observations"] == len(budgets)
            assert len(result["holdout"]) == 4
            assert all(p["incumbent"]["output_digest"] == p["candidate"]["output_digest"]
                       for p in result["holdout"])
            budgets.add(result["candidate_budget"])
            assert not core.read_rules(tmp_path, binding)
        assert len(budgets) == policy.MAX_TRIALS
    finally:
        engine.close()
