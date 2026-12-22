"""Reproduce the 7+9 pairing loss with the real scheduler and a CPU stream stub."""

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu.strategy_probe import _stagger
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401

# Mixed seed 44117, in workload order. The second fixture puts three 55-row
# prompts in the prefix, as in the paired HTTP run. They are synthetic jobs.
DIRECT = (31, 55, 27, 31, 55, 26, 31, 55, 35, 31, 55, 26, 31, 55, 30, 31)
HTTP = (31, 55, 31, 55, 26, 55, 31, 31, 55, 27, 26, 31, 55, 30, 31, 35)


@pytest.fixture
def trial(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    engine._moe_bins = False
    engine._moe_burst = True
    monkeypatch.setattr(ge.time, "sleep", lambda _: pytest.fail("regroup must never wait"))
    return engine, calls


@pytest.mark.parametrize("columns", [False, True])
@pytest.mark.parametrize("lengths", [DIRECT, HTTP])
def test_seven_plus_nine_recovers_the_26_and_31_pairs_without_losing_streams(trial, lengths, columns):
    engine, calls = trial
    if columns:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    assert engine.profile_regroups == 0
    for iteration in range(3):
        if iteration == 1:
            engine.enable_profile_regroup()
        calls.clear()
        jobs = _jobs(lengths)
        polls, delivered = [], [[] for _ in jobs]
        for job, out in zip(jobs, delivered, strict=True):
            job.emit = out.append

        def admit(room, jobs=jobs, polls=polls):
            first = [j for j in jobs[:7] if j.first_ns]
            if not first or polls:
                return []
            polls.append((room, sorted(len(j.ids) for j in first)))
            return jobs[7:]

        before = engine.prefill_batch_calls, engine.prefill_batch_rows, engine.moe_column_calls
        served = engine.run(jobs[:7], admit=admit)
        assert all(a is b for a, b in zip(served, jobs, strict=True))
        assert polls == [(9, [31, 31, 55, 55] if iteration else sorted(lengths[:7]))]
        _check_jobs(engine, jobs)
        assert delivered == [job.tokens for job in jobs]
        counts = engine.prefill_batch_calls - before[0], engine.prefill_batch_rows - before[1]
        assert counts == ((6, 458) if iteration else (4, 344))
        assert engine.moe_column_calls - before[2] == (counts[0] if columns else 0)
        assert engine.profile_regroups == iteration
        assert engine._moe_cohort == engine.moe_cohort_deferrals == engine.full_fallback_rows == 0
        info = engine.summary()["prefill_batch"]
        assert "moe_cohort_deferrals" not in info and "profile_regroups" not in info
        starts = [[(token, slot) for token, pos, slot in batch if not pos] for batch in calls]
        assert sorted(len(batch) for batch, first in zip(calls, starts, strict=True) if len(first) == 2) == (
            [52, 62, 62, 62, 110, 110] if iteration else [62, 62, 110, 110])
        slots = {token: slot for group in starts for token, slot in group}
        assert sorted(slots.values()) == list(range(16))
        assert all(slots[token // 100 * 100] == slot for batch in calls for token, _, slot in batch)


@pytest.mark.parametrize("split", [6, 7, 8])
def test_only_one_poll_for_pending_singles_even_when_nobody_joins(trial, split):
    engine, _ = trial
    engine.enable_profile_regroup()
    jobs = _jobs(DIRECT[:split])
    waiting = []

    def admit(room):
        started = sum(bool(j.first_ns) for j in jobs)
        if 0 < started < len(jobs):
            waiting.append((room, started))
        return []

    engine.run(jobs, admit)
    assert waiting == [(16 - split, 4)]
    assert engine.profile_regroups == 1
    _check_jobs(engine, jobs)


def test_cancel_before_selection_and_during_deferral(trial):
    engine, calls = trial
    engine.enable_profile_regroup()
    jobs = _jobs(DIRECT)
    jobs[2].cancelled = lambda: True
    jobs[5].cancelled = lambda: bool(jobs[0].first_ns)
    _stagger(engine, jobs, 7)
    assert engine.profile_regroups == 1
    for index in (2, 5):
        job = jobs[index]
        assert job.reason == "cancelled" and not job.tokens and not job.first_ns
        assert all(token != job.ids[0] for batch in calls for token, _, _ in batch)
    _check_jobs(engine, [j for i, j in enumerate(jobs) if i not in (2, 5)])


@pytest.mark.parametrize("fault", ["too_many", "duplicate", "interrupt"])
def test_failed_second_admission_releases_slots_and_allows_clean_retry(trial, fault):
    engine, _ = trial
    engine.enable_profile_regroup()
    jobs = _jobs(DIRECT)

    def admit(room):
        if not jobs[0].first_ns:
            return []
        assert room == 9
        if fault == "interrupt":
            raise RuntimeError("interrupted")
        return jobs[7:] + [ge.Job([3], 3)] if fault == "too_many" else [jobs[5]]

    with pytest.raises(RuntimeError, match="regroup admission|interrupted"):
        engine.run(jobs[:7], admit)
    _clean(engine)
    jobs = _jobs(DIRECT)
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)


def test_native_failure_before_deferral_has_no_credit_or_residual_slots(trial, monkeypatch):
    engine, calls = trial
    engine.enable_profile_regroup()
    native = engine.L.llama_decode

    def decode(ctx, batch):
        status = native(ctx, batch)
        return 2 if len(calls) == 2 else status

    monkeypatch.setattr(engine.L, "llama_decode", decode)
    with pytest.raises(RuntimeError, match="llama_decode failed"):
        _stagger(engine, _jobs(DIRECT), 7)
    _clean(engine)
    assert not engine.profile_regroups
    jobs = _jobs(DIRECT)
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)
    assert engine.profile_regroups == 1


def test_two_plus_fourteen_keep_the_same_native_schedule(trial):
    engine, calls = trial
    reference = _jobs(DIRECT)
    _stagger(engine, reference, 2)
    _check_jobs(engine, reference)
    expected = list(calls)
    calls.clear()
    engine.enable_profile_regroup()
    jobs = _jobs(DIRECT)
    _stagger(engine, jobs, 2)
    _check_jobs(engine, jobs)
    assert calls == expected and not engine.profile_regroups


@pytest.mark.parametrize("lengths", [
    DIRECT[:2], DIRECT[:4], DIRECT[:5], DIRECT[:9], DIRECT,
    [149] * 7, [149] * 4, [31] * 7, [26, 26, 31, 31, 55, 55], list(range(26, 33)),
    [26, 26, 31, 31, 55, 55, 65],
])
def test_unrelated_loads_preserve_every_native_row(trial, lengths):
    engine, calls = trial
    traces = []
    for enabled in (False, True):
        if enabled:
            engine.enable_profile_regroup()
        calls.clear()
        jobs = _jobs(lengths)
        engine.run(jobs, admit=lambda _: [])
        _check_jobs(engine, jobs)
        traces.append(list(calls))
    assert traces[0] == traces[1] and engine.profile_regroups == 0


def test_no_admission_or_hardware_probe_cannot_defer(trial):
    engine, _ = trial
    engine.enable_profile_regroup()
    jobs = _jobs(DIRECT[:7])
    engine.run(jobs)
    _check_jobs(engine, jobs)
    jobs = _jobs(DIRECT)
    jobs[3].hardware_probe = True
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)
    assert not engine.profile_regroups


def test_drift_after_enabling_never_uses_stale_permission(trial):
    engine, _ = trial
    engine.enable_profile_regroup()
    engine._moe_ordered = True
    jobs = _jobs(DIRECT)
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)
    assert not engine.profile_regroups and engine.prefill_batch_calls == 4


def test_reject_incompatible_engines_and_conflicting_trials(trial, monkeypatch):
    engine, _ = trial
    for field, value in (("seqs", 8), ("_free", [0]), ("gpu_layers", 0), ("recurrent", False),
                         ("settings", {"kv_unified": True}), ("_argmax_only", None), ("full_fallback_rows", 1),
                         ("prefill_batch", False), ("prefill_batch_long", True), ("pack", True),
                         ("_moe_ordered", True), ("_moe_burst", False), ("_moe_cohort", 7), ("_moe_bins", True),
                         ("_moe_short", 3), ("_moe_odd", True), ("_moe_join", True), ("_moe_late_pair", True),
                         ("_moe_handoff", True), ("_moe_lead", 1), ("_moe_triple", True), ("prefix_reuse", True),
                         ("pool", True), ("policy", True), ("pilot", True), ("admission_budgets", {"small": 128})):
        with monkeypatch.context() as patch:
            patch.setattr(engine, field, value)
            with pytest.raises(ValueError, match="regroup"):
                engine.enable_profile_regroup()
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL")
    with pytest.raises(ValueError, match="regroup"):
        engine.enable_profile_regroup()
    assert not engine._profile_regroup and not engine.profile_regroups
