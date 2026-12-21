"""Admission and cancellation at the first pair on the recurrent stub, without a model."""
import pytest

from lab.portable_gpu import pair_first
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401

PREFIX = [31, 26, 31, 55, 55, 26, 27]


@pytest.fixture
def cold(streams):  # noqa: F811
    engine, calls = streams
    engine._moe_bins = False
    engine._moe_burst = True
    return engine, calls


def _verify(result, jobs, joined, *, executed=True):
    served, stats = result
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert stats["selected"] is True and stats["first_indices"] == [1, 5]
    assert stats["first_pair_executed"] is executed
    assert stats["serving_authorized"] is stats["performance_evidence"] is False
    assert type(stats["released"]) is int and stats["released"] == len(PREFIX) - 2
    assert type(stats["joined"]) is int and stats["joined"] == joined


@pytest.mark.parametrize("initial,joined", [(7, 0), (5, 1), (7, 3), (7, 9)])
def test_reserve_deferred_slots_and_count_only_one_join_window(cold, initial, joined):
    engine, calls = cold
    jobs = _jobs(PREFIX + [27, 31, 31, 55, 55, 26, 26, 35, 35])
    delivered, polls = [], []
    for i, job in enumerate(jobs):
        job.emit = lambda token, i=i: delivered.append((i, token))
    waiting = jobs[7 + joined:]

    def admit(room):
        polls.append(room)
        if len(polls) == 1:
            # An extra pair member on this poll changes the shortest ready pair.
            assert room == 16 - initial and not calls and not delivered
            return jobs[initial:7]
        if len(polls) == 2:
            assert room == 9 and len(calls) == 1
            assert sorted(delivered) == [(1, 201), (5, 601)]
            return jobs[7:7 + joined]
        # Arrivals during ordinary decode must not be hidden or credited to the join.
        assert 0 < room <= len(engine._free)
        count = min(room, 2)
        more = waiting[:count]
        del waiting[:count]
        return more

    _verify(pair_first.run(engine, jobs[:initial], admit), jobs, joined)
    assert not waiting
    _check_jobs(engine, jobs)
    for i, job in enumerate(jobs):
        assert [t for k, t in delivered if i == k] == job.tokens


@pytest.mark.parametrize("victims", [(1,), (5,), (1, 5), (6,), (1, 5, 6)])
def test_cancellation_during_delivery_preserves_emissions_and_all_other_jobs(cold, victims):
    engine, calls = cold
    jobs = _jobs(PREFIX + [27, 35])
    emitted = [[] for _ in jobs]
    cancelled = set()

    def emit(i, token):
        emitted[i].append(token)
        if i in victims:
            cancelled.add(i)
        if i == 1 and 6 in victims:
            cancelled.add(6)

    for i, job in enumerate(jobs):
        job.emit = lambda token, i=i: emit(i, token)
        job.cancelled = lambda i=i: i in cancelled
    arrivals = iter([[], jobs[7:]])
    _verify(pair_first.run(engine, jobs[:7], lambda room: next(arrivals, [])), jobs, 2)
    _check_jobs(engine, [job for i, job in enumerate(jobs) if i not in victims])
    for i in victims:
        job = jobs[i]
        assert job.reason == "cancelled" and job.finished_ns
        assert job.tokens == ([] if i == 6 else [job.ids[0] + 1])
    assert emitted == [job.tokens for job in jobs]
    if 6 in victims:
        assert not any(token == 700 for batch in calls for token, _, _ in batch)


def test_first_client_cancels_its_peer_before_delivery_without_credit_for_a_completed_pair(cold):
    engine, calls = cold
    jobs = _jobs(PREFIX + [31, 27])
    emitted = []
    jobs[5].emit = emitted.append
    jobs[5].cancelled = lambda: bool(jobs[1].tokens)
    arrivals = iter([[], jobs[7:]])
    result = pair_first.run(engine, jobs[:7], lambda room: next(arrivals, []))
    _verify(result, jobs, 2, executed=False)
    assert len(calls[0]) == 52
    assert jobs[5].reason == "cancelled" and not jobs[5].tokens and not emitted
    _check_jobs(engine, jobs[:5] + jobs[6:])


def test_admission_failure_after_first_pair_releases_slots_and_allows_cold_retry(cold):
    engine, calls = cold
    jobs = _jobs(PREFIX)

    def admit(room):
        if not calls:
            return []
        assert room == 9 and len(calls) == 1
        assert [job.tokens for job in jobs] == [[], [201], [], [], [], [601], []]
        raise RuntimeError("admission unavailable")

    with pytest.raises(RuntimeError, match="admission unavailable"):
        pair_first.run(engine, jobs, admit)
    _clean(engine)
    assert jobs[1].reason == jobs[5].reason == "cancelled"
    retry = _jobs(PREFIX + [27] * 9)
    arrivals = iter([[], retry[7:]])
    _verify(pair_first.run(engine, retry[:7], lambda room: next(arrivals, [])), retry, 9)
    _check_jobs(engine, retry)
