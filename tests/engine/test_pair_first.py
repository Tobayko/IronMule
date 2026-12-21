"""Model-free checks of a private first-pair scheduling proposal."""
from collections import Counter
from itertools import product

import pytest

from lab.portable_gpu import pair_first
from lab.portable_gpu.strategy_probe import _INTERLEAVE, _prompts, _stagger
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401
from tests.engine.test_pair_first_integrity import cold  # noqa: F401


def _mixed():
    class Fixture:
        def encode(self, *args, **kwargs):
            return list(range(128))

    prompts = _prompts(Fixture(), 16, True, 4, modern=True)
    return [len(prompts[i]) for i in _INTERLEAVE]


def _pairs(lengths):
    return sum(n // 2 for n in Counter(lengths).values())


def test_all_mixed_partitions_preserve_the_possible_pairs_when_remainder_joins():
    # This checks a combinatorial bound. It cannot establish real arrival order.
    counts = Counter(_mixed())
    tested = selected = 0
    for sizes in product(*(range(n+1) for n in counts.values())):
        prefix = Counter(dict(zip(counts, sizes, strict=True)))
        lengths = sorted(prefix.elements(), reverse=True)
        if not 1 <= len(lengths) < 16:
            continue
        tested += 1
        chosen = pair_first.first_pair(lengths)
        if not chosen:
            continue
        selected += 1
        i, j = chosen
        assert i < j and lengths[i] == lengths[j] == min(k for k, v in prefix.items() if v >= 2)
        tail = counts - prefix
        remainder = [n for k, n in enumerate(lengths) if k not in chosen]
        assert 1 + _pairs(remainder + list(tail.elements())) == _pairs(_mixed())
        assert 1 + _pairs(remainder) == _pairs(lengths)
    assert tested == 1438
    assert selected == 1336


@pytest.mark.parametrize("split,pairs", [(2, 5), (7, 5), (10, 4), (13, 5)])
def test_exact_job_order_and_unmodified_ordinary_control_on_both_sides(cold, split, pairs):  # noqa: F811
    engine, calls = cold
    lengths = _mixed()
    traces = []
    for enabled in (False, True, False):
        jobs = _jobs(lengths)
        before = engine.prefill_batch_calls
        calls.clear()
        late = jobs[split:]

        def admit(room, jobs=jobs, late=late):
            if not any(job.first_ns for job in jobs[:split]) or not late:
                return []
            assert len(late) <= room
            result = late.copy()
            late.clear()
            return result

        if not enabled:
            if split == 13:
                assert engine.run(jobs[:split], admit) == jobs and not late
            else:
                _stagger(engine, jobs, split)
            assert engine.prefill_batch_calls == before + pairs
            traces.append(calls.copy())
        else:
            served, proof = pair_first.run(engine, jobs[:split], admit)
            assert all(a is b for a, b in zip(served, jobs, strict=True)) and not late
            assert proof["selected"] is proof["first_pair_executed"] is (split != 2)
            assert proof["released"] == split - 2
            assert proof["joined"] == (16 - split if split != 2 else 0)
            assert engine.prefill_batch_calls - before == (6 if split != 2 else pairs)
            if split == 2:
                assert calls == traces[0]
        _check_jobs(engine, jobs)
    assert traces[0] == traces[1]


@pytest.mark.parametrize("lengths", [[149]*3, [26, 31, 55], [31, 31, 31], [26, 26, 55, 55],
                                     [26, 26, 65], [26, 26, 1], [26, 26, True], _mixed()])
def test_no_experiment_on_ineligible_prefix(lengths):
    assert not pair_first.first_pair(lengths)


@pytest.mark.parametrize("fault", ["overflow", "alias", "duplicate", "stale", "competing", "failed-join"])
def test_invalid_jobs_never_create_an_experiment_receipt(cold, fault):  # noqa: F811
    engine, calls = cold
    jobs = _jobs(_mixed())
    if fault == "stale":
        jobs[0].first_ns = 1
    if fault == "competing":
        engine._moe_bins = True

    def admit(room):
        if fault == "overflow":
            return jobs[7:] + _jobs([26])
        if fault == "alias":
            return [jobs[1]]
        if fault == "duplicate":
            return [jobs[8], jobs[8]]
        if fault == "failed-join" and calls:
            return [jobs[4]]
        return []

    with pytest.raises(ValueError):
        pair_first.run(engine, jobs[:7], admit)
    assert bool(calls) == (fault == "failed-join")
    _clean(engine)


@pytest.mark.parametrize("split,ordinary", [(7, 5), (10, 4)])
def test_one_poll_late_cannot_count_a_successful_merge(cold, split, ordinary):  # noqa: F811
    engine, calls = cold
    jobs = _jobs(_mixed())
    late = jobs[split:]
    before = engine.prefill_batch_calls

    def admit(room):
        # Hold the suffix back until every original prompt has actually run.
        if not late or not all(j.first_ns for j in jobs[:split]):
            return []
        assert len(late) <= room
        result = late.copy()
        late.clear()
        return result

    _, receipt = pair_first.run(engine, jobs[:split], admit)
    assert receipt["first_pair_executed"] and receipt["joined"] == 0
    assert engine.prefill_batch_calls - before == ordinary
    assert len(calls[0]) == (62 if split == 7 else 60)
    assert not late
    _check_jobs(engine, jobs)
