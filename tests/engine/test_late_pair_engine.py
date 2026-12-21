"""Model-free coverage of recurrent admission between two native prefills."""

import pytest

from ironmule import ggml_engine as ge
from ironmule import wave_policy
from ironmule.ggml_batch import PromptBatch, _Layout
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401


@pytest.fixture
def late_pair(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    assert wave_policy.LATE_PAIR == "after-first-pair-v1"
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    monkeypatch.setenv("IRONMULE_MOE_BURST", "1")
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "0")
    monkeypatch.setenv("IRONMULE_MOE_ORDERED", "0")
    monkeypatch.setenv("IRONMULE_MOE_LATE_PAIR", wave_policy.LATE_PAIR)
    engine._moe_burst = True
    engine._moe_late_pair = ge._late_pair_trial()
    return engine, calls


@pytest.mark.parametrize("columns,bins", [(False, False), (True, False), (False, True), (True, True)])
def test_second_pair_runs_after_first_delivery_without_a_decode_step(late_pair, columns, bins):
    engine, calls = late_pair
    engine._moe_bins = bins
    if columns:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    jobs = _jobs([128] * 4)
    seen = []
    for i, job in enumerate(jobs):
        job.emit = lambda token, i=i: seen.append((i, token))
    checks = []

    def admit(room):
        if len(calls) == 1 and not checks:
            assert seen == [(0, 101), (1, 201)]
            checks.append(room)
            return jobs[3:]
        return []

    assert engine.run(jobs[:3], admit) == jobs
    _check_jobs(engine, jobs)
    assert checks == [13] and engine.moe_late_pair_checks == engine.moe_late_pairs == 1
    assert [len(call) for call in calls[:2]] == [256, 256]
    assert {row[2] for row in calls[1]} == {2, 3}
    assert [i for i, _ in seen[:4]] == [0, 1, 2, 3]


@pytest.mark.parametrize("suffix", ["empty", "several", "cancelled", "different", "limit"])
def test_other_admissions_remain_ordinary_pending(late_pair, suffix):
    engine, calls = late_pair
    jobs = _jobs([128, 128, 128, 129 if suffix == "different" else 128, 128])
    extra = jobs[3:] if suffix == "several" else jobs[3:4] if suffix != "empty" else []
    if suffix == "cancelled":
        extra[0].cancelled = lambda: True
    if suffix == "limit":
        extra[0].limit += 1
    checks = []

    def admit(room):
        if len(calls) == 1 and not checks:
            checks.append(room)
            return extra
        return []

    assert engine.run(jobs[:3], admit) == jobs[:3] + extra
    assert checks == [13] and engine.moe_late_pair_checks == 1 and engine.moe_late_pairs == 0
    assert [len(call) for call in calls[:2]] == [256, 128]
    _check_jobs(engine, jobs[:3] + ([job for job in extra if job.reason != "cancelled"]))
    if suffix == "cancelled":
        assert extra[0].reason == "cancelled" and not extra[0].tokens


@pytest.mark.parametrize("fault", ["admit", "decode"])
def test_failed_poll_or_second_prefill_does_not_strand_any_slot(late_pair, fault, monkeypatch):
    engine, calls = late_pair
    jobs = _jobs([128] * 4)
    original = engine._group_prefill

    def decode(group):
        if fault == "decode" and group[0][0] == 2:
            raise RuntimeError("native failure")
        return original(group)

    def admit(room):
        if len(calls) == 1:
            if fault == "admit":
                raise RuntimeError("admission failure")
            return jobs[3:]
        return []

    monkeypatch.setattr(engine, "_group_prefill", decode)
    with pytest.raises(RuntimeError, match="failure"):
        engine.run(jobs[:3], admit)
    assert engine.moe_late_pair_checks == 1 and engine.moe_late_pairs == 0
    _clean(engine)


@pytest.mark.parametrize("width,enabled", [(3, False), (4, True), (5, True), (16, True)])
def test_disabled_and_wider_initial_waves_never_extra_poll(late_pair, width, enabled):
    engine, _ = late_pair
    engine._moe_late_pair = enabled
    jobs = _jobs([128] * width)
    assert engine.run(jobs, lambda room: []) == jobs
    _check_jobs(engine, jobs)
    assert engine.moe_late_pair_checks == engine.moe_late_pairs == 0


def test_binding_does_not_change_legacy_and_conflicts_fail_closed(late_pair, monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    with pytest.raises(ValueError, match="late pair"):
        ge._late_pair_trial()
    monkeypatch.delenv("IRONMULE_MOE_LATE_PAIR")
    assert ge._late_pair_trial() is False


def test_cancel_during_first_delivery_prevents_both_poll_and_singleton_prefill(late_pair):
    engine, calls = late_pair
    jobs = _jobs([128] * 3)
    jobs[2].cancelled = lambda: bool(jobs[0].tokens)
    assert engine.run(jobs, lambda room: []) == jobs
    assert jobs[2].reason == "cancelled" and not jobs[2].tokens
    assert not any(row[2] == 2 for batch in calls for row in batch)
    assert not engine.moe_late_pair_checks and not engine.moe_late_pairs
    _check_jobs(engine, jobs[:2])


def test_waiting_singleton_cancelled_during_poll_never_prefills(late_pair):
    engine, calls = late_pair
    jobs = _jobs([128] * 4)
    cancelled = False
    jobs[2].cancelled = lambda: cancelled

    def admit(room):
        nonlocal cancelled
        if len(calls) == 1 and not cancelled:
            cancelled = True
            return jobs[3:]
        return []

    assert engine.run(jobs[:3], admit) == jobs
    assert jobs[2].reason == "cancelled" and jobs[2].tokens == []
    assert [len(call) for call in calls[:2]] == [256, 128]
    assert calls[1][0][0] == 400
    assert engine.moe_late_pair_checks == 1 and engine.moe_late_pairs == 0
    _check_jobs(engine, [jobs[0], jobs[1], jobs[3]])
