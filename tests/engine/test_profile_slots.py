"""Model-free invariants for the offline cold-slot learner and split verifier."""
from __future__ import annotations

from fractions import Fraction
from itertools import permutations, product
from types import SimpleNamespace

import pytest

from ironmule.ggml_engine import Job
from lab.portable_gpu import paired_35b
from lab.portable_gpu import profile_slots as slots
from lab.portable_gpu import profile_slots_replay as replay
from lab.portable_gpu import profile_slots_worker as cpu


def _samples(short=15):
    # Synthetic shape. A different lifetime changes which block should move.
    return tuple(tuple((n, 2 if n == short else 7) for n in lengths) for lengths in (
        [10] * 4 + [15] * 3 + [20] * 4 + [25] * 5,
        [10] * 6 + [15] * 4 + [20] * 4 + [25] * 2,
    ))


def _cost(outputs):
    return sum(len(replay._geometry([i for i, n in enumerate(outputs) if n > k]))
               for k in range(1, max(outputs)))


@pytest.mark.parametrize("bins", [
    {26: [2, 3], 27: [3], 30: [2, 3, 4], 31: [3, 3, 3, 4], 35: [2], 55: [6] * 5},
    {26: [2, 3], 27: [3], 30: [2], 31: [2, 3, 3, 4, 4, 4], 35: [2], 55: [6] * 5},
    {4: [2, 2, 7], 7: [1, 3], 10: [1, 5, 6], 12: [7]},
])
def test_boundary_math_matches_exhaustive_survivor_runs(bins):
    choices = [set(permutations(values)) for values in bins.values()]
    for size, right in product(bins, (False, True)):
        gains = []
        for tie in product(*choices):
            rest = list(tie)
            moved = rest.pop(list(bins).index(size))
            rest.insert(len(rest) if right else 0, moved)
            gains.append(_cost(sum(tie, ())) - _cost(sum(rest, ())))
        assert slots._gain(bins, size, right) == (min(gains), Fraction(sum(gains), len(gains)))


@pytest.mark.parametrize("short", [15, 20])
def test_changes_with_past_lifetime_without_seeing_the_next_answers(short):
    samples = _samples(short)
    plan = slots.learn(samples)
    assert plan is not None
    assert slots.learn(tuple(tuple(reversed(r)) for r in samples)) == plan
    for row in samples:
        lengths = [n for n, _ in row]
        route = plan.assign(lengths)
        assert sorted(route) == list(range(16))
        new = [lengths[route.index(i)] for i in range(16)]
        # Moving the last bin to the left can be equivalent to moving
        # the short-lived penultimate bin to the right.
        assert short in (new[0], new[-1])
        assert _cost([2 if n == short else 7 for n in new]) == 6
        assert all(route[i] == route[i - 1] + 1 for i in range(1, 16) if lengths[i - 1] == lengths[i])
    with pytest.raises(ValueError, match="unknown wave"):
        plan.assign([10] * 16)


def test_no_move_when_no_benefit_or_disagreement():
    assert slots.learn(_samples(999)) is None
    assert slots.learn((_samples()[0], _samples(999)[1])) is None


@pytest.mark.parametrize("bad", [(0, 4), (True, 4), (3, 0), (3, 33), (3, True), (2.0, 1)])
def test_bad_training_bucket(bad):
    a, b = _samples()
    with pytest.raises(ValueError):
        slots.learn(((bad, *a[1:]), b))


@pytest.mark.parametrize("n", [0, 1, 2, 8, 15, 17])
def test_partial_history_cannot_train(n):
    a, b = _samples()
    with pytest.raises(ValueError):
        slots.learn((a, (b * 2)[:n]))


def _setup():
    plan = slots.learn(_samples())
    engine = SimpleNamespace(_free=[], _kept={}, memory=None,
                             L=SimpleNamespace(llama_memory_seq_pos_max=lambda _, seq: -1))
    jobs = [Job([i] * n, paired_35b.MAX_TOKENS) for i, n in enumerate(plan.shapes[0])]
    fresh = [(i, j, 0) for i, j in enumerate(jobs)]
    return engine, fresh, jobs, plan


def test_relabels_only_the_empty_claims_in_place():
    engine, fresh, jobs, plan = _setup()
    before = list(fresh)
    held = cpu._place(engine, fresh, jobs, plan)
    assert [s for s, _, _ in fresh] == list(plan.assign(plan.shapes[0]))
    assert all(held[s] is j and j is old and keep == 0
               for (s, j, keep), (_, old, _) in zip(fresh, before, strict=True))
    with pytest.raises(ValueError):
        cpu._place(engine, fresh, jobs, plan)


@pytest.mark.parametrize("problem", ["active", "kept", "pending", "free", "cancelled", "probe", "alias",
                                     "reuse", "draft", "token", "duplicate_slot", "order", "passed", "limit"])
def test_failed_precondition_leaves_mapping_intact(problem):
    engine, fresh, jobs, plan = _setup()
    if problem == "active":
        engine.L.llama_memory_seq_pos_max = lambda _, s: 0 if s == 12 else -1
    elif problem == "kept":
        engine._kept[4] = [1]
    elif problem == "pending":
        fresh.pop()
    elif problem == "free":
        engine._free.append(3)
    elif problem == "cancelled":
        jobs[3].cancelled = lambda: True
    elif problem == "probe":
        jobs[2].hardware_probe = True
    elif problem == "alias":
        jobs[-1] = jobs[-2]
    elif problem == "reuse":
        fresh[0] = (0, jobs[0], 1)
    elif problem == "draft":
        jobs[6].early_token = 9
    elif problem == "token":
        jobs[2].tokens.append(1)
    elif problem == "duplicate_slot":
        fresh[5] = (3, jobs[5], 0)
    elif problem == "order":
        fresh.reverse()
    elif problem == "passed":
        jobs[6].passed_over = 1
    else:
        jobs[2].limit = 2
    before = list(fresh)
    with pytest.raises(ValueError):
        cpu._place(engine, fresh, jobs, plan)
    assert before == fresh


def test_native_split_record_is_not_an_input_batch_or_text():
    capture = cpu.NativeSplits()
    capture.begin()
    capture.log(1, b"init: input batch info:\n", None)
    capture.log(1, b"ubatch_print:   n_tokens = 1\n", None)
    capture.log(1, b"token message\nubatch_add: added ubatch to split:\n", None)
    assert capture.parts == [] and capture.pending is None
    with pytest.raises(ValueError):
        capture.end([[7]], 1)


def _events():
    return [b"ubatch_add: added ubatch to split:\n", b"ubatch_print:   n_tokens = 2\n",
            b"ubatch_print:   n_seq_tokens = 1\n", b"ubatch_print:   n_seqs = 2\n",
            b"ubatch_print:   n_seqs_unq = 2\n", b"ubatch_print:   seq_id_unq = [ 3 4 ]\n"]


@pytest.mark.parametrize("fault", ["duplicate", "missing", "jump", "width", "extra", "trailing"])
def test_reject_ambiguous_dispatch(fault):
    events = _events()
    good = cpu.NativeSplits()
    good.begin()
    for msg in events:
        good.log(1, msg, None)
    assert good.end([[3, 4]], 1) == [[3, 4]]
    if fault == "duplicate":
        events.insert(2, events[1])
    elif fault == "missing":
        events.pop(3)
    elif fault == "jump":
        events[-1] = events[-1].replace(b"3 4", b"3 5")
    elif fault == "width":
        events[2] = events[2].replace(b"1", b"2")
    elif fault == "extra":
        events += _events()
    else:
        events.append(events[0])
    capture = cpu.NativeSplits()
    capture.begin()
    for msg in events:
        capture.log(1, msg, None)
    with pytest.raises(ValueError):
        capture.end([[3, 4]], 1)


@pytest.mark.parametrize("value", [True, -3, 0, float("inf"), 1.0, "4"])
def test_timings_require_real_positive_integer_counts(value):
    with pytest.raises(ValueError):
        replay._ns(value)


def test_corrupt_history_fails_before_decompression(tmp_path):
    p = tmp_path / "fake.zip"
    p.write_bytes(b"not the recorded G1 comparison")
    with pytest.raises(ValueError, match="archive"):
        slots.controls(p)


def test_controlled_order_strictly_precedes_the_next_candidate():
    # Guarantees that assigned sequences change when only the observed lifetime changes.
    left, right = _samples(15), _samples(20)
    a, b = slots.learn(left), slots.learn(right)
    lengths = [n for n, _ in left[0]]
    assert a.assign(lengths) != b.assign(lengths)


@pytest.mark.parametrize("order", [[1, 0], [1, 2, 2], []])
def test_bad_active_rows_are_not_group_counts(order):
    with pytest.raises(ValueError):
        cpu.runs(order)


def test_observed_decode_geometry_is_independent_of_the_prediction():
    expected = [[0, 1], [3], [5, 6]]
    assert cpu.runs([0, 1, 3, 5, 6]) == replay._geometry([0, 1, 3, 5, 6]) == expected


def test_replay_rejects_borrowed_timing_or_slots():
    requests = [{"length": 9, "tokens": [4, 1], "correct": True, "slot": i} for i in range(16)]
    clock = {"prefill": [[i] for i in range(16)], "first_ns": [7] * 16, "finished_ns": [11] * 16, "elapsed_ns": 13, "decode_ns": 3}
    assert replay._timings(clock, requests)["accuracy"] == 1
    for changes in ({"first_ns": [12] * 16}, {"first_ns": [7] * 15}, {"finished_ns": [14] * 16},
                    {"elapsed_ns": 3}, {"decode_ns": 0}, {"decode_ns": 5}, {"first_ns": [7, 6] + [7] * 14},
                    {"finished_ns": [12, 11] + [12] * 14}):
        with pytest.raises(ValueError):
            replay._timings({**clock, **changes}, requests)
    with pytest.raises(ValueError):
        replay._same({"slot": 1}, {"slot": True}, "bool is not a slot")
