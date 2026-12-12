"""Exercise cache pressure, interruptions and reuse without relying on timing or a model download."""
import random
from collections import Counter

import pytest

from ironmule import ggml_engine as ge
from tests.engine.test_early_prefill import packed
from tests.engine.test_ggml_engine import _pool_engine, _streams_engine, _stub_engine


def test_new_suffix_can_reclaim_the_kept_sequence_it_is_about_to_replace():
    pool, _ = _pool_engine(cells=100)
    first = list(range(90))
    seq, _ = pool.place(first, 8)
    pool.release(seq, first)
    # A cold run would fit. The 80 obsolete tokens must not block their own replacement.
    assert pool.place(first[:10] + [900] * 80, 8) == (seq, 10)
    assert pool.used == 10 and pool.used + sum(pool.reserve.values()) == pool.cells


def test_shared_suffix_held_by_a_running_peer_cannot_be_reclaimed_twice():
    pool, _ = _pool_engine(cells=120)
    first = list(range(90))
    seq, _ = pool.place(first, 8)
    pool.sync(seq, first, 8)
    peer, keep = pool.place(first[:86] + [999], 6)
    assert keep == 86
    pool.sync(peer, first[:86] + [999], 6)
    pool.release(seq, first)
    candidate = first[:10] + [900] * 80
    assert pool.place(candidate, 8) is None
    assert pool.tokens[peer] == first[:86] + [999]
    pool.release(peer, None)
    assert pool.place(candidate, 8) == (seq, 10)


def test_one_sequence_shared_pool_makes_progress_at_the_context_limit(monkeypatch):
    engine, _, _ = _stub_engine(seqs=1)
    engine.seq_ctx = 64
    engine.pool = ge.SharedPool(engine, 64, 1, 4, ge.MAX_DRAFT_SLACK)
    original = engine.pool.place
    attempts = 0

    def bounded(*args):
        nonlocal attempts
        attempts += 1
        assert attempts <= 2, "idle shared pool is retrying without any possible state change"
        return original(*args)

    monkeypatch.setattr(engine.pool, "place", bounded)
    job = ge.Job(list(range(60)), 4)
    engine.run([job])
    assert job.tokens == [7] * 4 and job.reason == "length"
    assert engine.pool.used == 63 and engine.free_slots() == 1


def test_cancel_inside_early_delivery_retains_exact_observed_prefix(monkeypatch):
    engine, _, _, _ = packed(monkeypatch)
    emitted = []
    first = ge.Job([1, 2, 3], 4, emit=emitted.append, cancelled=lambda: bool(emitted))
    other = ge.Job([5, 6], 4)
    engine.run([first, other])
    assert first.tokens == emitted == [7]
    assert first.reason == "cancelled" and first.early_token is None
    assert 0 < first.first_ns <= first.finished_ns
    assert other.tokens == [7] * 4
    assert engine._free == list(range(engine.seqs))


def test_failed_decode_discards_padding_in_an_idle_stream_before_reuse(monkeypatch):
    engine, _, _ = _streams_engine()
    decode = engine.L.llama_decode

    def fail_after_writing(ctx, batch):
        status = decode(ctx, batch)
        if batch.n_tokens == 3 and not batch.logits[1]:
            return -2
        return status

    monkeypatch.setattr(engine.L, "llama_decode", fail_after_writing)
    jobs = [ge.Job([n, n], limit) for n, limit in [(2, 7), (3, 1), (4, 7)]]
    with pytest.raises(RuntimeError, match="llama_decode"):
        engine.run(jobs)
    assert engine._free == list(range(engine.seqs))
    # No leftover placeholder beyond the cached prefix, even when reusing all kept tokens.
    monkeypatch.setattr(engine.L, "llama_decode", decode)
    following = [ge.Job([8, 8], 2), ge.Job([3, 3, 9], 2)]
    engine.run(following)
    assert [job.tokens for job in following] == [[7, 7], [7, 7]]


def test_rejected_partial_trim_discards_cache_and_recomputes_before_reuse():
    pool, calls = _pool_engine(cells=100)
    first = list(range(90))
    seq, _ = pool.place(first, 8)
    pool.release(seq, first)
    remove = pool.e.L.llama_memory_seq_rm
    pool.e.L.llama_memory_seq_rm = lambda *args: remove(*args) and args[-2] == -1
    other, reused = pool.place(first[:10] + [900] * 80, 8)
    assert not reused and pool.used == 0
    assert calls == [("rm", seq, 10, -1), ("rm", seq, -1, -1)]
    assert pool.longest(first) == (None, 0)
    assert pool.tokens[other] == []


@pytest.mark.parametrize("seed", [31, 733, 20261119])
def test_shared_pool_under_repeated_branch_trim_evict_and_cancel(seed):
    """Check every transition against a flat reference count and a full scan for matching prefixes."""
    rng = random.Random(seed)
    pool, calls = _pool_engine(cells=256)
    ids = set(pool.free_ids)
    running = {}
    counts = Counter()
    for iteration in range(1500):
        if iteration and iteration % 250 == 0:
            pool.reset()
            running.clear()
            assert set(pool.free_ids) == ids and not pool.used
            pool.keep_cells = rng.choice([None, 0, 64, 128])
        if running and (not pool.slots() or rng.randrange(3) == 0):
            seq = rng.choice(list(running))
            tokens, left = running.pop(seq)
            cancel = rng.randrange(4) == 0
            pool.release(seq, None if cancel else tokens + [9] * rng.randint(0, left))
            counts["cancel" if cancel else "keep"] += 1
        else:
            base = rng.choice(list(pool.tokens.values())) if pool.tokens else []
            split = rng.randint(0, min(len(base), 128))
            prompt = base[:split] + [rng.randrange(16) for _ in range(rng.choice((1, 2, 8, 63, 64, 65)))]
            limit = rng.randint(1, 16)

            def match(held, prompt=prompt):
                return next((i for i, (a, b) in enumerate(zip(held, prompt)) if a != b),
                            min(len(held), len(prompt)))

            longest = max((match(row) for row in pool.tokens.values()), default=0)
            seq, shared = pool.longest(prompt)
            assert shared == longest
            assert (seq is None) == (shared == 0)
            if seq is not None:
                assert match(pool.tokens[seq]) == longest
            result = pool.place(prompt, limit)
            if result is None:
                assert running, (iteration, "an empty pool can always admit this workload")
                counts["wait"] += 1
            else:
                seq, keep = result
                assert keep == min(longest, len(prompt) - 1)
                assert pool.tokens[seq] == prompt[:keep] and seq not in running
                pool.sync(seq, prompt, limit)
                running[seq] = (prompt, limit)
                counts["reuse"] += bool(keep)

        assert pool.active == set(running) == pool.reserve.keys()
        assert not pool.active.intersection(pool.kept)
        assert set(pool.tokens) == set(pool.nodes) == pool.active.union(pool.kept)
        assert len(pool.free_ids) + len(pool.tokens) == len(ids)
        assert set(pool.free_ids) | set(pool.tokens) == ids
        assert pool.ref == Counter(n for row in pool.nodes.values() for n in row)
        assert pool.used + sum(pool.reserve.values()) <= pool.cells
        for seq, (prompt, _) in running.items():
            assert pool.tokens[seq] == prompt
    assert all(counts[key] >= 20 for key in ("reuse", "keep", "cancel", "wait"))
    assert any(op[0] == "cp" for op in calls)


def test_group_drafts_require_prices_room_and_positive_expected_gain():
    from ironmule.speculation import StepPolicy

    policy = StepPolicy(8)
    offers = [([8, 9, 10], 2), ([], 0)]
    trial = ge._draft_group
    assert trial(policy, offers, [5, 5], {}) == 0
    assert trial(policy, offers, [5, 5], {2: .02}) == 0
    assert trial(policy, offers, [5, 5], {2: .02, 4: .08}) == 0
    prices = {2: .02, 4: .02, 6: .02, 8: .02}
    assert trial(policy, offers, [1, 5], prices) == 0
    assert trial(policy, offers, [2, 5], prices) == 1
    assert trial(policy, offers, [5, 5], prices) == 3
    assert trial(StepPolicy(4), offers, [5, 5], prices) == 1
    assert trial(policy, [([], 0)] * 2, [5, 5], prices) == 0
    for _ in range(500):
        policy.observe_drafts(2, 3, 0)
    assert trial(policy, offers, [5, 5], prices) == 0


def test_group_draft_rejects_bad_guesses_and_keeps_each_kv_stream_aligned(monkeypatch):
    from ironmule.speculation import StepPolicy

    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    engine, calls, _ = _streams_engine()
    engine.gpu_layers = 1  # exercise the opt-in scheduling decision on the stub
    engine.pad_prices = {n: .02 for n in range(1, 17)}
    engine.padded = 0
    engine.policy = StepPolicy(16)
    engine.policy.choose = lambda offers: [0] * len(offers)
    engine.collective = type("Index", (), {
        "draft": lambda self, ids, room: (([12, 8, 9][:room], 4) if ids[0] == 10 else ([], 0)),
        "add": lambda *args: None,
    })()
    for _ in range(3):
        streams = [[] for _ in range(4)]
        jobs = [ge.Job([10 + i, 11], 11, emit=streams[i].append) for i in range(4)]
        engine.run(jobs)
        assert all(j.tokens == streams[i] == [7] * 11 for i, j in enumerate(jobs))
        assert all(j.reason == "length" for j in jobs)
        assert engine.free_slots() == 4
    assert engine.policy.tried[4] > 0 and not engine.policy.taken[4]
    assert engine.padded > 0
    assert any(len(call) >= 8 and any(tok == 12 for tok, _, _ in call) for call in calls)


def test_group_prices_are_replayed_and_malformed_prices_refused(monkeypatch):
    from ironmule.compare_learning import _replay_engine_type

    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    binding = {"pad_to": [], "draft_prices": [[1, .01], [2, .015]]}
    replay = _replay_engine_type(binding, None)
    engine = replay.__new__(replay)
    engine.max_rows = 16
    assert engine.measure_padding() == {}
    assert engine.pad_prices == {1: .01, 2: .015}
    for bad in ([2, .01], [True, .03], [33, .01], [3, float("nan")], [3, 0.]):
        binding["draft_prices"] = [[2, .01], bad]
        with pytest.raises(ValueError, match="draft calibration"):
            engine.measure_padding()
