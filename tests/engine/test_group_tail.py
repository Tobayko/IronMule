"""One-pass split-KV speculative depth on uneven and fragmented request groups."""
from collections import Counter

import pytest

from ironmule import ggml_engine as ge
from ironmule.speculation import CollectiveIndex, Continuations, StepPolicy
from tests.engine.test_ggml_engine import _streams_engine


def test_continuations_disambiguate_by_suffix_prompt_and_votes_and_evict_old_answers():
    index = Continuations()
    a, b = map(index.signature, ([1, 2, 3, 5], [6, 9, 8, 7]))
    assert index.draft(a, [1], 3) == ([], 0)
    index.add(a, [1, 2, 3, 4, 5])
    index.add(a, [1, 2, 3, 4, 6])
    index.add(a, [1, 2, 9, 9, 9])
    index.add(b, [1, 2, 8, 8, 8])
    assert index.draft(a, [1, 2], 3) == ([3, 4, 6], 312)
    assert index.draft(b, [1, 2], 3) == ([8, 8, 8], 302)
    assert index.draft(b, [1, 2, 3], 1) == ([4], 313)
    assert index.draft(a, [4], 1) == ([6], 301)
    assert index.draft(a, [], 3) == index.draft(a, [4], 0) == ([], 0)
    for _ in range(64):
        index.add(a, list(range(20, 200)))
    assert len(index.answers) == 64 and len(index.answers[0][1]) == 128
    assert index.draft(a, [1, 2], 1) == ([], 0)
    assert len(index.signature(list(range(1024)))) == 124


def test_rectangle_prices_all_streams_even_across_gaps_and_skipped_shapes():
    policy = StepPolicy(32)
    offers = [([8, 9, 10], 2), ([], 0)]
    left = [17, 1]
    # Two real jobs span eight streams. Only an observed price for the actual rectangle counts.
    assert policy.rectangle(offers, left, 8, 3, {2: .02, 4: .02, 8: .02}) == 0
    prices = {8: .02, 16: .06, 32: .024}
    assert policy.rectangle(offers, left, 8, 3, prices) == 3
    assert policy.rectangle(offers, left, 8, 2, prices) == 0
    assert policy.rectangle(offers, left, 8, 0, prices) == 0
    assert policy.rectangle(offers, left[::-1], 8, 3, prices) == 0
    assert policy.rectangle(offers, left, 8, 3, {8: .02, 16: .023}) == 1
    assert policy.rectangle(offers, [2, 17], 8, 3, {8: .02, 16: .023}) == 0
    for _ in range(policy.PROBES):
        policy.observe_step(8, .021, False)
        policy.observe_step(32, .052, True)
    assert policy.rectangle(offers, left, 8, 3, prices) == 0


def test_rectangle_learns_to_reject_unhelpful_offers_and_prefers_real_longest_job_progress():
    policy = StepPolicy(32)
    offers = [([8, 9, 10], 303)] * 8
    costs = {8: .02, 16: .023, 24: .026, 32: .029}
    assert policy.rectangle(offers, [31] * 8, 8, 3, costs) == 1
    for _ in range(10):
        policy.observe_drafts(303, 3, 3)
    assert policy.rectangle(offers, [31] * 8, 8, 3, costs) == 3
    for _ in range(500):
        policy.observe_drafts(303, 3, 0)
    assert policy.rectangle(offers, [31] * 8, 8, 3, costs) == 0


def _tail_engine(monkeypatch, collective=True):
    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    monkeypatch.setattr(ge, "DRAFT_TAIL", True)
    engine, calls, _ = _streams_engine()
    engine.gpu_layers = 1  # only the scheduler sees GPU prices
    engine.pad_prices = {n: .02 for n in range(1, 33)}
    engine.padded = 0
    engine.policy = StepPolicy(32)
    engine.collective = CollectiveIndex() if collective else None
    engine.admission_ubatch = 16
    return engine, calls


def test_tail_verifies_uneven_limits_and_mid_batch_holes_without_another_pass(monkeypatch):
    engine, calls = _tail_engine(monkeypatch)
    engine.run([ge.Job([22, 23, 24], 16)])
    calls.clear()
    observed = [[] for _ in range(4)]
    limits = (13, 2, 1, 13)
    jobs = [ge.Job([30 + i, 31, 32], n, emit=observed[i].append) for i, n in enumerate(limits)]
    engine.run(jobs)
    assert observed == [j.tokens for j in jobs] == [[7] * n for n in limits]
    assert all(j.reason == "length" for j in jobs)
    rectangles = [call for call in calls if any(t == 1 for t, _, _ in call)]
    assert rectangles and any(len(call) == 16 for call in rectangles)
    assert all(len(call) <= 16 and len(set(Counter(s for _, _, s in call).values())) == 1 for call in rectangles)
    assert engine.policy.times[16] and engine.padded > 0
    assert engine.policy.taken[301] > 0
    assert engine.free_slots() == 4
    for seq in engine._free:
        top = engine.L.llama_memory_seq_pos_max(engine.memory, seq)
        assert top + 1 == len(engine._kept[seq])


def test_tail_honours_physical_context_even_for_one_remaining_token(monkeypatch):
    engine, calls = _tail_engine(monkeypatch)
    engine.seq_ctx = 18
    engine.run([ge.Job([3, 4, 5], 10)])
    calls.clear()
    jobs = engine.run([ge.Job([9] * 16, 2), ge.Job([3, 4, 5], 10)])
    assert [j.tokens for j in jobs] == [[7] * 2, [7] * 10]
    assert all(pos < 18 for call in calls for _, pos, _ in call)


@pytest.mark.parametrize("role", ["cancel", "hardware", "disabled"])
def test_tail_does_not_index_cancelled_or_probe_answers_and_respects_collective_opt_out(monkeypatch, role):
    engine, _ = _tail_engine(monkeypatch, collective=role != "disabled")
    stream = []
    job = ge.Job([14, 15, 16], 9, emit=stream.append, hardware_probe=role == "hardware")
    if role == "cancel":
        job.cancelled = lambda: len(stream) == 3
    engine.run([job])
    assert stream == [7] * (3 if role == "cancel" else 9)
    history = engine.policy.continuations
    if role == "disabled":
        assert history is None
    else:
        assert history is not None and not history.answers


def test_tail_separates_machine_bindings(monkeypatch):
    from ironmule import ggml_binary

    monkeypatch.setattr(ge, "ggml_devices", list)
    monkeypatch.setattr(ggml_binary, "identity", dict)
    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    monkeypatch.setattr(ge, "DRAFT_TAIL", False)
    group = ge.machine_key()
    monkeypatch.setattr(ge, "DRAFT_TAIL", True)
    monkeypatch.setattr(ge, "COLLECTIVE", True)
    collective = ge.machine_key()
    monkeypatch.setattr(ge, "COLLECTIVE", False)
    assert len({group, collective, ge.machine_key()}) == 3
