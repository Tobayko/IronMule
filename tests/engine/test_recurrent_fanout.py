"""Confirm shared-prefix safety and work attribution without a GPU."""

import random
from itertools import product

import pytest

from ironmule.ggml_engine import Job
from lab.portable_gpu.recurrent_fanout import Fanout, FanoutEngine, partition
from tests.engine.test_recurrent_verification import candidate, clean


def brute(pairs, cap, price):
    """Enumerate all contiguous segments, including untouched single pairs."""
    if not pairs:
        return 0
    best = brute(pairs[1:], cap, price)
    for count in range(1, len(pairs) + 1):
        ids = [row[1].ids for group in pairs[:count] for row in group]
        for cut in range(2, min(len(ids[0]) - 2, cap // len(ids)) + 1):
            if all(row[:cut] == ids[0][:cut] for row in ids):
                gain = (cut - price.copy_rows) * (len(ids) - 1) - price.launch_rows
                best = max(best, gain + brute(pairs[count:], cap, price))
    return best


def test_partition_is_globally_optimal_under_the_native_capacity():
    rng = random.Random(89021)
    for n, cap, tax in product((1, 2, 3, 4), (7, 16, 43), (0, 7, 16)):
        ids = [[1] * 2 + [rng.randrange(2) for _ in range(8)] for _ in range(n * 2)]
        if n > 1:
            ids[0][:8] = ids[1][:8]
        groups = [[(j, Job(ids[j], 1), 0) for j in (i, i + 1)] for i in range(0, 2 * n, 2)]
        policy = Fanout("share", tax, 1)
        segments = partition(groups, cap, policy)
        assert partition(groups, cap, Fanout("repeat", tax, 1)) == segments
        end = gain = 0
        for a, b, cut in segments:
            width = (b - a) * 2
            assert end <= a < b <= n and width * cut <= cap
            assert all(row[:cut] == ids[2 * a][:cut] for row in ids[2 * a:2 * b])
            gain += (cut - policy.copy_rows) * (width - 1) - policy.launch_rows
            end = b
        assert gain == brute(groups, cap, policy)


@pytest.mark.parametrize("reason", ["cancelled", "residual", "gap", "probe", "warm", "reused", "finished"])
def test_partition_excludes_at_risk_streams(reason):
    a, b = Job([4] * 20, 1), Job([4] * 20, 1)
    if reason == "cancelled":
        b.cancelled = lambda: True
    if reason == "residual":
        b.tokens.append(7)
    if reason == "probe":
        b.hardware_probe = True
    if reason == "reused":
        b.reused = 1
    if reason == "finished":
        b.reason = "length"
    pair = [(0, a, 0), (2 if reason == "gap" else 1, b, int(reason == "warm"))]
    assert not partition([pair], 256, Fanout("share", 0, 0))


@pytest.mark.parametrize("mode", ["repeat", "share", "missing", "damaged"])
def test_one_native_prefix_and_two_pairs_or_retire_before_delivery(monkeypatch, mode):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    e, calls, _ = candidate(physical=128)
    e.__class__ = FanoutEngine
    e.fanout, e.events, e.fanout_failed = Fanout("repeat" if mode == "repeat" else "share", 3, 1), [], False
    e.gpu_layers = 0
    e.admission_ubatch = 128
    copies = []

    def copy(memory, src, dest, first, last):
        copies.append((src, dest, first, last))
        if mode == "missing" and dest == 2:
            return
        n = e.L.llama_memory_seq_pos_max(memory, src) + 1 - int(mode == "damaged")
        # Populate the stub stream, then exclude this KV transfer from model calls.
        e._decode([(1, i, dest, False) for i in range(n)])
        calls.pop()

    e.L.llama_memory_seq_cp = copy
    jobs = [Job([1] * 12 + [i + 2, 3], 3) for i in range(4)]
    if mode in ("missing", "damaged"):
        with pytest.raises(ValueError, match="missing prefix"):
            e.run(jobs)
        assert not any(j.tokens for j in jobs)
        with pytest.raises(ValueError, match="retired"):
            e.run(jobs)
        return
    assert e.run(jobs) == jobs and all(j.tokens == [7, 7, 7] for j in jobs)
    assert list(map(len, calls)) == [12 if mode == "share" else 48, 4, 4, 4, 4]
    assert copies == ([(0, j, 0, -1) for j in range(1, 4)] if mode == "share" else [])
    assert e.events == [{"source": 0, "width": 4, "prefix": 12, "prompt": 14,
                         "copies": len(copies), "saved_rows": 12 * len(copies)}]
    clean(e)
    assert e.run([Job([5, 6, 9], 1)])[0].tokens == [7] and not e.events
    clean(e)
