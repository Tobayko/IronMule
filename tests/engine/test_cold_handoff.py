"""Model-free compact decoding and KV ownership checks for the private cold handoff."""
import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu.strategy_probe import _INTERLEAVE
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401

LENGTHS = (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55)
STAGGER = tuple(LENGTHS[i] for i in _INTERLEAVE)


@pytest.fixture
def trial(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    for key, value in {"ARGMAX": "1", "MOE_BURST": "1", "MOE_GATHER": "0", "MOE_ORDERED": "0",
                       "MOE_HANDOFF": "cold-regroup-v1"}.items():
        monkeypatch.setenv("IRONMULE_" + key, value)
    engine._moe_bins = False
    engine._moe_burst = True
    engine._moe_handoff = ge._handoff_trial()
    return engine, calls


def _event(engine):
    prefill = engine.summary()["prefill_batch"]
    assert prefill["moe_handoff_checks"] == 1
    event, = prefill["moe_handoff_events"]
    for key in ("initial", "early", "arrived"):
        assert prefill["moe_handoff_" + key] == len(event[key])
    assert prefill["moe_handoff_joint"] == event["joint"]
    return event


@pytest.mark.parametrize(("lengths", "split", "early", "pairs"), [
    (STAGGER, 2, [31], 5), (STAGGER, 7, [31, 31], 6), (STAGGER, 10, [30, 30], 6),
    ((31, 30, 26, 26, 27, 30, 30, 31, 31, 31, 35, 55, 55, 55, 55, 55), 2, [30], 6),
    ((31, 31, 55, 31, 26, 26, 27, 30, 31, 31, 31, 35, 55, 55, 55, 55), 4, [31, 31], 6),
    ((55, 26), 2, [26], 0), ((30, 30, 35), 3, [30, 30], 1),
])
@pytest.mark.parametrize("columns", [False, True])
def test_one_native_call_then_reserved_poll_and_compact_joint_decode(trial, lengths, split, early, pairs, columns):
    engine, calls = trial
    if columns:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    jobs = _jobs(lengths)
    emitted, polls = [], []
    for i, job in enumerate(jobs):
        job.emit = lambda token, i=i: emitted.append((i, token))

    def admit(room):
        if len(calls) != 1:
            return []
        assert not polls
        assert [lengths[i] for i, _ in emitted] == early
        assert all(token == jobs[i].ids[0]+1 for i, token in emitted)
        polls.append(room)
        return jobs[split:]

    assert engine.run(jobs[:split], admit) == jobs
    _check_jobs(engine, jobs)
    assert polls == [16-split]
    assert engine.prefill_batch_calls == pairs
    assert engine.moe_column_calls == (pairs if columns else 0)
    remaining = list(lengths)
    for n in early:
        remaining.remove(n)
    slots = early + sorted(remaining)
    assert _event(engine) == {"initial": sorted(lengths[:split]), "arrived": sorted(lengths[split:]),
                              "early": early, "joint": len(jobs), "slots": slots}
    initial = next(i for i, call in enumerate(calls) if call[0][1] > 0)
    assert initial == len(jobs) - pairs
    by_slot = {}
    for batch in calls[:initial]:
        fresh = [(token, seq) for token, pos, seq in batch if not pos]
        assert len(fresh) == 1 or len(fresh) == 2 and fresh[0][1]+1 == fresh[1][1]
        for token, seq in fresh:
            assert seq not in by_slot and lengths[token//100-1] == slots[seq]
            by_slot[seq] = token
    assert calls[initial] == [(by_slot[i]+1, n, i) for i, n in enumerate(slots)]
    assert not engine.moe_join_steps and not engine.full_fallback_rows
    assert engine.compact_rows == sum(j.limit for j in jobs)


@pytest.mark.parametrize("lengths", [(26,), (31, 31), (26, 31, 55), (31, 31, 55, 55), (149, 149, 149),
                                     (26, 26, 65), (1, 26, 26), STAGGER])
def test_ineligible_prefix_matches_original_native_trace(trial, lengths):
    engine, calls = trial
    traces = []
    for enabled in (False, True):
        engine._moe_handoff = enabled
        calls.clear()
        jobs = _jobs(lengths)
        engine.run(jobs, lambda room: [])
        _check_jobs(engine, jobs)
        traces.append(list(calls))
        assert ("moe_handoff_checks" in engine.summary()["prefill_batch"]) is enabled
    assert traces[0] == traces[1]
    assert engine.moe_handoff_checks == 0


@pytest.mark.parametrize("fault", ["raise", "overflow", "duplicate", "prefill", "decode"])
def test_fault_releases_slots_and_allows_clean_retry(trial, fault, monkeypatch):
    engine, calls = trial
    jobs = _jobs([26, 26, 30, 30])
    decode = engine.L.llama_decode

    def fail(ctx, batch):
        status = decode(ctx, batch)
        return 2 if (fault == "decode" and batch.n_tokens == 4 or
                     fault == "prefill" and batch.n_tokens == 60) else status

    def admit(room):
        if len(calls) == 1:
            if fault == "raise":
                raise RuntimeError("failed handoff")
            if fault == "overflow":
                return _jobs([41] * (room+1))
            if fault == "duplicate":
                return [jobs[2]]
            return jobs[3:]
        return []

    with monkeypatch.context() as patch:
        patch.setattr(engine.L, "llama_decode", fail)
        with pytest.raises(RuntimeError, match="handoff|llama_decode"):
            engine.run(jobs[:3], admit)
    _clean(engine)
    assert not engine.moe_handoff_joint
    calls.clear()
    retry = _jobs([26, 26, 30])
    engine.run(retry, lambda room: [])
    _check_jobs(engine, retry)
    assert _event(engine)["joint"] == 3


def test_cancellation_during_first_delivery_cannot_receive_joint_credit(trial):
    engine, calls = trial
    jobs = _jobs([26, 26, 31, 31])
    jobs[2].cancelled = lambda: bool(jobs[0].tokens)
    assert engine.run(jobs[:3], lambda room: jobs[3:] if len(calls) == 1 else []) == jobs
    _check_jobs(engine, [jobs[0], jobs[1], jobs[3]])
    assert jobs[2].reason == "cancelled" and not jobs[2].tokens
    assert _event(engine)["joint"] == 0
    assert not any(token == 300 for call in calls for token, _, _ in call)


def test_only_cold_greedy_eligible_jobs_and_independent_slots(trial, monkeypatch):
    engine, _ = trial
    jobs = _jobs([26, 26, 31])
    assert engine._handoff_start(jobs, 83) == jobs[:2]
    assert not engine._handoff_start(jobs, 82)
    for key, value in (("_moe_bins", True), ("_moe_late_pair", True), ("_moe_join", True),
                       ("_moe_ordered", True), ("_moe_burst", False), ("_moe_short", 3),
                       ("_moe_lead", 1), ("_moe_cohort", 7), ("_moe_odd", True),
                       ("prefill_batch", False), ("settings", {"kv_unified": True}), ("seqs", 15),
                       ("_free", list(range(1, 16))), ("_argmax_only", None), ("full_fallback_rows", 1),
                       ("prefix_reuse", True), ("pack", True), ("policy", object()), ("gpu_layers", 0)):
        with monkeypatch.context() as patch:
            patch.setattr(engine, key, value)
            assert not engine._handoff_start(jobs, 83), key
    for key, value in (("hardware_probe", True), ("limit", 1), ("limit", 65), ("limit", True),
                       ("reused", 1), ("first_ns", 1), ("tokens", [3]), ("passed_over", 1)):
        with monkeypatch.context() as patch:
            patch.setattr(jobs[-1], key, value)
            assert not engine._handoff_start(jobs, 83), key


def test_feature_requires_private_gate_and_excludes_conflicting_modes(trial, monkeypatch, tmp_path):
    path = tmp_path / "test.gguf"
    path.write_bytes(b"synthetic")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")
    key = ge.gate_key(str(path), str(path))
    with monkeypatch.context() as patch:
        patch.delenv("IRONMULE_MOE_HANDOFF")
        assert not ge._handoff_trial()
        assert key != ge.gate_key(str(path), str(path))
    for name in ("ARGMAX", "GGML_REDUCTION_TRIAL", "GGML_PREFILL_BATCH", "MOE_BURST",
                 "MOE_GATHER", "MOE_ORDERED", "MOE_TRIPLE", "MOE_HANDOFF"):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="handoff"):
            patch.setenv("IRONMULE_" + name, "bad")
            ge._handoff_trial()
    for mode in ("BINS", "LEAD", "JOIN", "COHORT", "SHORT", "ODD", "LATE_PAIR"):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setenv("IRONMULE_MOE_" + mode, "1")
            ge._handoff_trial()
