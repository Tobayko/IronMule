"""Verify short leads on the recurrent stream stub, including deferred admissions."""
import pytest

from ironmule import ggml_engine as ge
from lab.portable_gpu.strategy_probe import _INTERLEAVE, _stagger
from tests.engine.test_moe_prefill import _wide_engine


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 0)
    engine, calls = _wide_engine()
    engine._moe_lead = 1
    engine._moe_burst = True
    engine.seqs = 16
    engine._free = list(range(engine.seqs))
    engine._threadpool = None
    engine.pad_prices = {}
    return engine, calls


def _jobs(lengths, limit=3):
    return [ge.Job([i + 11] * length, limit) for i, length in enumerate(lengths)]


@pytest.mark.parametrize("mode,first_rows,leads", [(1, (31, 26), 2), (2, (55, 26), 1)])
def test_staggered_waves_use_only_eligible_leads_and_exact_streams(trial, mode, first_rows, leads):
    engine, calls = trial
    engine._moe_lead = mode
    lengths = [26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55]
    for split, first in zip((2, 10), first_rows, strict=True):
        calls.clear()
        jobs = _jobs([lengths[i] for i in _INTERLEAVE], limit=12)
        _stagger(engine, jobs, split)
        assert len(calls[0]) == first
        assert all(j.tokens == [7] * 12 and j.reason == "length" for j in jobs)
        for job in jobs:
            rows = [(pos, seq) for call in calls for token, pos, seq in call if token == job.ids[0]]
            assert rows == [(i, rows[0][1]) for i in range(len(job.ids))]
        assert engine.free_slots() == 16 and not engine._kept
    assert engine.moe_leads == engine.summary()["prefill_batch"]["moe_leads"] == leads
    assert engine.prefill_batch_calls == 5 + 5


@pytest.mark.parametrize("slots,count,expected", [
    (16, 4, 0), (16, 5, 1), (16, 7, 1), (16, 10, 1), (16, 15, 1), (16, 16, 0),
    (8, 2, 0), (8, 3, 1), (13, 3, 0), (13, 4, 1),
])
def test_reactive_lead_depends_on_total_slots_and_keeps_room_for_streamed_work(trial, slots, count, expected):
    engine, calls = trial
    engine._moe_lead = 2
    engine.seqs = slots
    engine._free = list(range(slots))
    jobs = _jobs([26, 26] + [31] * (slots - 2))
    seen = []

    def admit(room):
        if seen or not jobs[0].first_ns:
            return []
        seen.append((room, sum(bool(j.first_ns) for j in jobs)))
        return jobs[count:]

    served = engine.run(jobs[:count], admit=admit)
    if count < slots:
        assert seen == [(slots - count, 2 if expected else count)]
    assert engine.moe_leads == expected and len(calls[0]) == 52
    assert all(a is b and a.tokens == [7] * 3 and a.reason == "length" for a, b in zip(jobs, served, strict=True))
    assert engine.free_slots() == slots and not engine._kept


@pytest.mark.parametrize("count,expected", [(5, 0), (6, 1)])
def test_cancelled_prompt_does_not_inflate_live_fraction(trial, count, expected):
    engine, calls = trial
    engine._moe_lead = 2
    jobs = _jobs([9, 12] + [22] * (count - 2))
    jobs[0].cancelled = lambda: True
    engine.run(jobs, admit=lambda _: [])
    assert jobs[0].reason == "cancelled" and not jobs[0].first_ns
    assert all(token != 11 for call in calls for token, _, _ in call)
    assert len(calls[0]) == (12 if expected else 44)
    assert engine.moe_leads == expected


@pytest.mark.parametrize("lengths,width", [([64, 2, 2, 12], 2), ([64, 2, 3, 12], 1)])
def test_admission_reserves_waiting_suffix_and_returns_original_order(trial, lengths, width):
    engine, calls = trial
    jobs = _jobs(lengths + [3] * 12)
    seen = []

    def admit(room):
        if not any(j.first_ns for j in jobs) or seen:
            return []
        seen.append((room, sum(bool(j.first_ns) for j in jobs)))
        return jobs[4:]

    served = engine.run(jobs[:4], admit=admit)
    assert seen == [(12, width)] and engine.moe_leads == 1
    assert len(calls[0]) == 2 * width
    assert all(a is b and a.reason == "length" for a, b in zip(jobs, served, strict=True))
    assert all(len({seq for _, _, seq in call}) <= 2 for call in calls if call[0][0] >= 11)


def test_cancelled_jobs_neither_justify_nor_consume_a_lead(trial):
    engine, calls = trial
    for lengths in ([9, 12, 12], [9, 12, 64]):
        calls.clear()
        jobs = _jobs(lengths)
        jobs[0].cancelled = lambda: True
        engine.run(jobs, admit=lambda _: [])
        assert jobs[0].reason == "cancelled" and not jobs[0].first_ns
        assert all(token != 11 for call in calls for token, _, _ in call)
        assert all(j.reason == "length" for j in jobs[1:])
        assert engine.moe_leads == int(lengths[-1] == 64)


def test_deferred_cancellation_and_no_second_lead_even_if_leader_finishes(trial):
    engine, calls = trial
    jobs = _jobs([9, 21, 33, 42], limit=1)
    jobs[1].cancelled = lambda: bool(jobs[0].first_ns)
    engine.run(jobs, admit=lambda _: [])
    assert jobs[1].reason == "cancelled" and not jobs[1].tokens
    assert [len(call) for call in calls] == [9, 42, 33]
    assert engine.moe_leads == 1 and engine.free_slots() == 16


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("lengths", [[12], [31] * 5, [1] + [21] * 4, [31] * 4 + [65], [149] * 4 + [150], [31, 55] * 8])
def test_ineligible_waves_identical_to_disabled_trial(trial, lengths, mode):
    engine, calls = trial
    engine._moe_lead = mode
    engine.run(_jobs(lengths), admit=lambda _: [])
    original = list(calls)
    assert engine.moe_leads == 0
    calls.clear()
    engine._moe_lead = 0
    engine.run(_jobs(lengths), admit=lambda _: [])
    assert calls == original
    assert "moe_leads" not in engine.summary()["prefill_batch"]


@pytest.mark.parametrize("mode", [1, 2])
def test_direct_or_budgeted_runs_and_other_strategies_cannot_lead(trial, monkeypatch, mode):
    engine, _ = trial
    engine._moe_lead = mode
    lengths = [26, 27, 27, 28, 29]
    engine.run(_jobs(lengths))
    engine.admission_budgets = {"other": 1}
    engine.run(_jobs(lengths), admit=lambda _: [])
    engine.admission_budgets = {}
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 26)
    engine.run(_jobs(lengths), admit=lambda _: [])
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 0)
    assert engine.moe_leads == 0
    for name in ("pilot", "drafter", "policy", "_moe_triple", "_moe_short", "prefix_reuse"):
        with monkeypatch.context() as patch:
            patch.setattr(engine, name, True)
            assert engine._lead_width(_jobs(lengths), 512) == 0


def test_lead_gate_isolated_and_incompatible_widths_fail_closed(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")
    monkeypatch.setenv("IRONMULE_GGML_PREFILL_BATCH", "1")
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "0")
    monkeypatch.setenv("IRONMULE_MOE_SHORT", "0")

    def key(value):
        monkeypatch.setenv("IRONMULE_MOE_LEAD", value)
        return ge.gate_key(str(model), str(model))

    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL", raising=False)
    assert key("2") == key("1") == key("0")
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    assert len({key("0"), key("1"), key("2")}) == 3
    for invalid in ("true", "02", "3"):
        with pytest.raises(ValueError):
            key(invalid)
    for mode in ("1", "2"):
        key(mode)
        assert type(ge._lead_trial()) is int and ge._lead_trial() == int(mode)
        for name, value in (("IRONMULE_MOE_TRIPLE", "1"), ("IRONMULE_MOE_SHORT", "3")):
            with monkeypatch.context() as patch, pytest.raises(ValueError):
                patch.setenv(name, value)
                key(mode)
