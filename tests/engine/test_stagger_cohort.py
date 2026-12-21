"""CPU checks for bounded first-admission pairing on the real recurrent scheduler."""

from types import SimpleNamespace

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu.strategy_probe import _INTERLEAVE, _prompts, _stagger
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401


@pytest.fixture
def cohort(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    monkeypatch.setenv("IRONMULE_MOE_COHORT", "7")
    engine._moe_bins = ge._bin_trial()
    engine._moe_cohort = ge._cohort_trial()
    return engine, calls


def _mixed():
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: list(range(128)))
    prompts = _prompts(tokenizer, 16, True, 2, modern=True)
    return _jobs([len(prompts[i]) for i in _INTERLEAVE])


@pytest.mark.parametrize("target", [5, 6, 7, 8])
def test_direct_split_matrix_and_exact_short_dispatch(cohort, target):
    engine, calls = cohort
    engine._moe_ordered = target in (5, 7)
    if target >= 7:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    cumulative = 0
    for split, pairs, rows in [(2, 5, 394), (5, 4, 342), (6, 5, 404), (7, 5, 404), (8, 5, 404), (10, 4, 342)]:
        expected = abs(split - target) <= 1
        traces = []
        for enabled in (False, True):
            engine._moe_cohort = target if enabled else 0
            calls.clear()
            jobs = _mixed()
            before = engine.prefill_batch_calls, engine.prefill_batch_rows, engine.moe_column_calls
            _stagger(engine, jobs, split)
            _check_jobs(engine, jobs)
            traces.append(list(calls))
            fired = enabled and expected
            cumulative += int(fired)
            assert engine.moe_cohort_deferrals == cumulative
            info = engine.summary()["prefill_batch"]
            if enabled:
                assert info["moe_cohort_deferrals"] == cumulative
            else:
                assert "moe_cohort_deferrals" not in info
            count = 6 if fired else pairs
            assert engine.prefill_batch_calls - before[0] == count
            assert engine.prefill_batch_rows - before[1] == (456 if fired else rows)
            assert engine.moe_column_calls - before[2] == (count if target >= 7 else 0)
            prefills = [call for call in calls if call[0][1] == 0]
            assert len(prefills) == 16 - count
            assert all(26 <= len(call) <= 110 for call in prefills)
            slots = {token: seq for call in prefills for token, pos, seq in call if pos == 0}
            assert sorted(slots.values()) == list(range(16))
            assert all(seq == slots[token // 100 * 100] for call in calls for token, _, seq in call)
        assert (traces[0] != traces[1]) is expected
    assert not engine.moe_leads and not engine.moe_bin_moves


def test_seven_plus_nine_reserves_three_slots_without_wait_or_reordering(cohort, monkeypatch):
    engine, calls = cohort
    monkeypatch.setattr(ge.time, "sleep", lambda _: pytest.fail("unexpected admission wait"))
    jobs = _mixed()
    admissions = []
    late = jobs[7:]

    def admit(room):
        if not jobs[0].first_ns or not late:
            return []
        admissions.append((room, [i for i, job in enumerate(jobs) if job.first_ns]))
        assert room == len(late)
        rows = list(late)
        late.clear()
        return rows

    served = engine.run(jobs[:7], admit=admit)
    assert admissions == [(9, [0, 1, 4, 5])]
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert [[t for t, pos, _ in call if pos == 0] for call in calls[:2]] == [[100, 600], [200, 500]]
    assert engine.moe_cohort_deferrals == 1
    _check_jobs(engine, jobs)


def test_no_new_arrivals_run_every_pair_now_then_each_odd_tail_exactly_once(cohort):
    engine, calls = cohort
    jobs = _jobs([26] * 5 + [31, 35])
    seen = []

    def admit(room):
        if jobs[0].first_ns and not jobs[4].first_ns:
            seen.append((room, [i for i, job in enumerate(jobs) if job.first_ns]))
        return []

    engine.run(jobs, admit=admit)
    assert seen == [(9, [0, 1, 2, 3])]
    assert engine.moe_cohort_deferrals == 1
    assert [len(call) for call in calls if call[0][1] == 0] == [52, 52, 26, 31, 35]
    _check_jobs(engine, jobs)


def test_cancellation_before_pair_selection_and_during_deferral(cohort):
    engine, calls = cohort
    jobs = _mixed()[:7]
    jobs[4].cancelled = lambda: True
    jobs[3].cancelled = lambda: bool(jobs[0].first_ns)
    engine.run(jobs, admit=lambda _: [])
    assert [len(call) for call in calls if call[0][1] == 0] == [62, 26, 27, 55]
    assert engine.moe_cohort_deferrals == 1
    assert all(jobs[i].reason == "cancelled" and not jobs[i].tokens for i in (3, 4))
    _check_jobs(engine, [j for i, j in enumerate(jobs) if i not in (3, 4)])


@pytest.mark.parametrize("lengths", [
    [26, 26, 31, 31, 32, 32], [26, 27, 28, 29, 30, 31, 32], [26] * 7, [149] * 7,
    [26, 26, 31, 32, 33, 34, 65], [26, 26, 31, 32, 33, 34, 1], [26, 26, 31, 32, 33],
])
def test_no_trigger_preserves_all_rows(cohort, lengths):
    engine, calls = cohort
    traces = []
    for mode in (0, 7):
        engine._moe_cohort = mode
        calls.clear()
        jobs = _jobs(lengths)
        engine.run(jobs, admit=lambda _: [])
        traces.append(list(calls))
        _check_jobs(engine, jobs)
    assert traces[0] == traces[1] and not engine.moe_cohort_deferrals


def test_requires_cold_unbudgeted_partial_queue_with_validated_configuration(cohort, monkeypatch):
    engine, _ = cohort
    jobs = _mixed()[:7]
    engine.run(jobs)
    assert not engine.moe_cohort_deferrals
    jobs = sorted(_mixed()[:7], key=lambda job: len(job.ids))
    for name, value in (("_moe_bins", True), ("_moe_short", 3), ("_moe_lead", 1), ("_moe_triple", True),
                        ("prefill_batch", False), ("pack", True), ("prefix_reuse", True), ("pool", True),
                        ("recurrent", False), ("gpu_layers", 0), ("settings", {"kv_unified": True}),
                        ("_kept", {0: [1]}), ("_argmax_only", None), ("policy", True), ("pilot", True),
                        ("drafter", True), ("admission_budgets", {"small": 512}), ("admission_ubatch", 109)):
        with monkeypatch.context() as patch:
            patch.setattr(engine, name, value)
            assert not engine._cohort_pairs(jobs, 512)
    with monkeypatch.context() as patch:
        patch.setattr(ge, "PROMPT_BUDGET", 512)
        assert not engine._cohort_pairs(jobs, 512)
    assert not engine._cohort_pairs(jobs, sum(len(j.ids) for j in jobs) - 1)
    assert engine._cohort_pairs(jobs, 512) == jobs[-4:]
    jobs[0].hardware_probe = True
    assert not engine._cohort_pairs(jobs, 512)


def test_failed_second_prefill_releases_active_and_newly_claimed_streams(cohort, monkeypatch):
    engine, _ = cohort
    decode = engine.L.llama_decode

    def fail(ctx, batch):
        status = decode(ctx, batch)
        return 2 if batch.token[0] == 300 else status

    with monkeypatch.context() as patch:
        patch.setattr(engine.L, "llama_decode", fail)
        with pytest.raises(RuntimeError, match="llama_decode failed"):
            _stagger(engine, _mixed(), 7)
    _clean(engine)
    jobs = _mixed()
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)


def test_each_learned_width_has_a_distinct_gate_and_no_conflicting_modes(cohort, monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")

    def key():
        return ge.gate_key(str(model), str(model))

    monkeypatch.delenv("IRONMULE_MOE_COHORT")
    assert ge._cohort_trial() == 0
    keys = {key()}
    for target in range(5, 9):
        monkeypatch.setenv("IRONMULE_MOE_COHORT", str(target))
        assert ge._cohort_trial() == target
        keys.add(key())
    assert len(keys) == 5
    for field, mode in (("COHORT", "07"), ("COHORT", "4"), ("COHORT", "9"), ("COHORT", "7.0"),
                        ("BINS", "late-bins-v1"), ("LEAD", "1"), ("SHORT", "3"), ("TRIPLE", "1")):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="cohort"):
            patch.setenv(f"IRONMULE_MOE_{field}", mode)
            key()
