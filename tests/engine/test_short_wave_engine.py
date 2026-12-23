"""Reproduce the two-singleton inversion on checked CPU streams. No GPU timing."""

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401


@pytest.fixture
def trial(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    engine._moe_bins = False
    monkeypatch.setattr(ge.time, "sleep", lambda _: pytest.fail("the engine must never wait for another job"))
    return engine, calls


@pytest.mark.parametrize("burst,packed", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("lengths", [(55, 26), (26, 55), (64, 2)])
def test_short_wave_reverses_only_the_two_prefill_calls(trial, burst, packed, lengths):
    engine, calls = trial
    engine._moe_burst = burst
    if burst:
        engine.enable_profile_regroup()
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    for iteration in range(3):
        if iteration == 1:
            engine.enable_profile_short()
        calls.clear()
        jobs = _jobs(lengths)
        short, long = sorted(jobs, key=lambda j: len(j.ids))
        events = []
        for job in jobs:
            job.emit = events.append
        compact = engine.compact_rows
        served = engine.run(jobs)
        _check_jobs(engine, jobs)
        assert all(a is b for a, b in zip(served, jobs, strict=True))
        assert engine.compact_rows - compact == len(events) == sum(j.limit for j in jobs)
        assert engine.profile_short_steps == iteration
        assert engine.profile_regroups == engine.prefill_batch_calls == engine.moe_column_calls == 0
        assert engine.prefill_batch_prompts == engine.prefill_batch_rows == engine.full_fallback_rows == 0
        if iteration == 0:
            reference = list(calls)
            assert events[:2] == [long.tokens[0], short.tokens[0]]
            continue
        assert calls == [reference[1], reference[0], *reference[2:]]
        assert events[:2] == [short.tokens[0], long.tokens[0]]
        assert calls[0] == [(token, pos, 0) for pos, token in enumerate(short.ids)]
        assert calls[1] == [(token, pos, 1) for pos, token in enumerate(long.ids)]


@pytest.mark.parametrize("late", [False, True])
def test_only_the_initial_poll_can_supply_the_second_prompt(trial, late):
    engine, calls = trial
    engine.enable_profile_short()
    jobs = _jobs([55, 26])
    waiting = [jobs[1]]

    def admit(room):
        if late and not jobs[0].tokens:
            return []
        return [waiting.pop()] if waiting and room else []

    served = engine.run(jobs[:1], admit)
    _check_jobs(engine, jobs)
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert engine.profile_short_steps == int(not late)
    assert len(calls[0]) == (55 if late else 26)


@pytest.mark.parametrize("lengths", [
    [26], [26, 26], [55, 55], [149, 149], [65, 26], [55, 1], [55, 26, 31],
    [26, 26, 55, 31], [31, 55, 27, 31, 55, 26, 31, 55, 35, 31, 55, 26, 31, 55, 30, 31],
])
def test_equal_rectangles_wider_loads_and_unrelated_lengths_are_untouched(trial, lengths):
    engine, calls = trial
    traces = []
    for enable in (False, True):
        if enable:
            engine.enable_profile_short()
        calls.clear()
        jobs = _jobs(lengths)
        engine.run(jobs, admit=lambda _: [])
        _check_jobs(engine, jobs)
        traces.append(list(calls))
    assert traces[0] == traces[1] and not engine.profile_short_steps


def test_cancel_from_first_callback_releases_other_slot_without_prefill(trial):
    engine, calls = trial
    engine.enable_profile_short()
    long, short = _jobs([55, 26])
    long.cancelled = lambda: bool(short.tokens)
    engine.run([long, short])
    _check_jobs(engine, [short])
    assert long.reason == "cancelled" and not long.tokens and not long.first_ns
    assert all(seq == 0 for batch in calls for _, _, seq in batch)
    assert not engine.profile_short_steps


@pytest.mark.parametrize("failure", ["first", "second", "emit"])
def test_failed_dispatch_cleans_both_streams_without_credit(trial, monkeypatch, failure):
    engine, calls = trial
    engine.enable_profile_short()
    native = engine.L.llama_decode

    def decode(ctx, batch):
        status = native(ctx, batch)
        if (failure, len(calls)) in (("first", 1), ("second", 2)):
            return 2
        return status

    def reject(_):
        raise RuntimeError("emit failed")

    jobs = _jobs([55, 26])
    if failure == "emit":
        jobs[0].emit = reject
    with monkeypatch.context() as patch:
        patch.setattr(engine.L, "llama_decode", decode)
        with pytest.raises(RuntimeError, match="failed"):
            engine.run(jobs)
    _clean(engine)
    assert engine.profile_short_steps == 0
    jobs = _jobs([55, 26])
    engine.run(jobs)
    _check_jobs(engine, jobs)
    assert engine.profile_short_steps == 1


def test_never_override_passed_over_jobs_or_hardware_probes(trial):
    engine, calls = trial
    engine.enable_profile_short()
    for field in ("passed_over", "hardware_probe"):
        calls.clear()
        jobs = _jobs([26, 55])
        setattr(jobs[0], field, 1 if field == "passed_over" else True)
        engine.run(jobs)
        _check_jobs(engine, jobs)
        assert len(calls[0]) == 55 and not engine.profile_short_steps


def test_enablement_and_actual_admission_both_require_a_compatible_context(trial, monkeypatch):
    engine, calls = trial
    for key, value in (("seqs", 8), ("_free", [0]), ("gpu_layers", 0), ("recurrent", False),
                       ("settings", {"kv_unified": True}), ("_argmax_only", None), ("full_fallback_rows", 1),
                       ("prefill_batch", False), ("pack", True), ("_moe_ordered", True), ("_moe_bins", True),
                       ("_moe_short", 3), ("prefix_reuse", True), ("policy", True), ("pilot", True),
                       ("admission_budgets", {"short": 64})):
        with monkeypatch.context() as patch:
            patch.setattr(engine, key, value)
            with pytest.raises(ValueError, match="profile short"):
                engine.enable_profile_short()
    assert not engine._profile_short
    engine.enable_profile_short()
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL")
    jobs = _jobs([55, 26])
    engine.run(jobs)
    _check_jobs(engine, jobs)
    assert len(calls[0]) == 55 and engine.profile_short_steps == 0
