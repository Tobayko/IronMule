"""Independent challenges for the true Q4_Kx8 by Q8_K replay and selector."""

import itertools
from collections import Counter

import numpy as np
import pytest

from lab.portable_gpu import dream_packed312 as replay

M = replay.M
gen = M.gen
data = gen.data


def test_native_low_and_high_header_programs_preserve_every_input_bit():
    # Raw packet order is [low.h0,low.h1,low.h2,high.h0,high.h1,high.h2].
    def scalar(packet):
        result = []
        for field in (0, 1):
            for base in (0, 12):
                for i in range(8):
                    low = packet[base + 4 * field + i % 4]
                    high = packet[base + 8 + i % 4]
                    result.append(
                        low & 63
                        if i < 4
                        else (low >> 6) * 16 + ((high >> (4 * field)) & 15)
                    )
        return bytes(result)

    program = gen.metadata()

    def model(packet):
        words = np.frombuffer(packet, "<u4").tolist()
        return b"".join(
            sum((words[s] >> b) & mask for s, b, mask in terms).to_bytes(4, "little")
            for terms in program
        )

    for i in range(192):
        value = (1 << i).to_bytes(24, "little")
        assert (
            model(value) == scalar(value)
            and sum(int(v).bit_count() for v in scalar(value)) == 1
        )
    for value in (bytes(range(24)), bytes([255]) * 24, bytes([0xC0, 0x33, 0x8B]) * 8):
        assert scalar(value) == model(value)


def test_packed_nibble_reduction_exact_under_signed_extrema_and_lane_crossings():
    spec = gen.reduction()
    for lo, hi in ((-128, 127), (127, -128), (0, 0)):
        coded = np.array(
            [[(v * (i + 3)) % 16 for v in range(32)] for i in range(8)], dtype=np.int64
        )
        direct = []
        packed = []
        scales = np.arange(1, 17, dtype=np.int64) * 3
        for group in range(4):
            for signed in (lo, hi):
                for channel in (2 * group, 2 * group + 1):
                    for odd in (0, 1):
                        idx = np.arange(32) % 8 // 4 == odd
                        packed.append(int(coded[channel, idx].sum() * signed))
        assert max(map(abs, packed)) <= spec["partial_bound"] < 32768
        products = np.array(packed) * scales[spec["shuffle"]]
        merged = products.reshape(16, 2).sum(axis=1)[spec["collapse"]]
        for j in range(8):
            direct.append(int(coded[j].sum() * (lo * scales[j] + hi * scales[j + 8])))
        assert (merged[:8] + merged[8:]).tolist() == direct
    assert 8 * 32 * 15 * 128 * 63 == spec["block_bound"] < 2**31


def test_q8_k_quantization_respects_first_peak_ties_and_block_sums():
    x = np.zeros((2, 2048), dtype="<f4")
    x[0, :6] = [127, -127, 0.5, -1.5, 2.5, -3.5]
    x[1, :6] = [-127, 127, 0.5, -1.5, 2.5, -3.5]
    y = data.quantize(x)
    assert y.nbytes == 16 * 292 and not y[:, 1:].tobytes().strip(b"\0")
    assert y[:, 0]["d"].tolist() == [-1, 1]
    assert y[:, 0]["q"][:, :6].tolist() == [
        [-127, 127, 0, 2, -2, 4],
        [-127, 127, 0, -2, 2, -4],
    ]
    assert y[:, 0]["s"][:, 0].tolist() == [4, -4]
    x[0, 0] = np.inf
    with pytest.raises(ValueError, match="input shape"):
        data.quantize(x)


def test_sections_never_omit_duplicate_or_reorder_a_native_control():
    v = M.verify
    first = {i: [] for i in range(128)}
    for t in gen.ROUNDS:
        seen = []
        for p in v.PARTS:
            tasks = list(v.schedule(t, p))
            assert len(tasks) == 1600
            for pos in range(0, 1600, 50):
                batch = tasks[pos : pos + 50]
                i = batch[0][0]
                seen.append(i)
                assert i % 4 == p and batch[:8] == [
                    (i, a, -1, -1, -1, a) for a in range(8)
                ]
                first[i].append(batch[8][1])
                assert Counter(b[1] for b in batch[8:]) == {j: 6 for j in range(1, 8)}
                for offset in range(8, 50, 6):
                    a = batch[offset][1]
                    for j in (0, 1):
                        o = (i + t + j) % 2
                        roles = ((0, 1, 2), (1, 0, 2))[o]
                        assert batch[offset + 3 * j : offset + 3 * j + 3] == [
                            (i, a, o, k, r, a if r == 1 else 0)
                            for k, r in enumerate(roles)
                        ]
        assert sorted(seen) == list(range(128))
    assert all(sorted(v) == list(range(1, 8)) for v in first.values())
    assert len(set(M.CV) & set(M.HELD)) == 0
    assert set(M.SMALL) < set(M.CV)
    for invalid in ((True, 1), (0, False), (1, 4), (8, 0)):
        with pytest.raises(ValueError):
            tuple(v.schedule(*invalid))


def test_deadline_and_failure_branches_cannot_recover_expired_rewards():
    cost = M.CPUBUDGET
    arms = [
        {"score": 0, "strict": False, "cost_ns": cost - 2},
        {"score": 17, "strict": True, "cost_ns": 2},
        {"score": 100, "strict": True, "cost_ns": 3},
    ]
    arms += [{"score": 0, "strict": False, "cost_ns": cost}] * 4
    on_time = replay.run(arms, (1, 2, 3), 2)
    assert (
        on_time["score"] == 17
        and on_time["first_ns"] == cost
        and on_time["regret"] == 83
    )
    late = replay.run(arms, (1, 3, 2), 2)
    assert late["overrun"] == 1 and late["spent_ns"] == cost + 1 and not late["hit"]
    direct = replay.run(arms, (2, 1, 3), 2)
    assert (
        direct["first_attempt"] == 1
        and direct["score"] == 100
        and direct["spent_ns"] == 5
    )
    assert (
        set(replay.ALL) == set(itertools.permutations(range(1, 8), 2))
        and len(replay.ALL) == 42
    )
    for proposal in ((1, 1), (1, 2, 1), (0, 1), (1, 8)):
        with pytest.raises(ValueError):
            replay.run(arms, proposal, 2)


def test_no_strict_hit_keeps_anchor_and_never_grants_a_recommendation():
    ids = M.CV
    x = {i: [i, 17, i % 3] for i in ids}
    y = {i: [[90000 + j, 0, 0, 1000] for j in range(7)] for i in ids}
    tags = {i: data.NAMES[i % 6] for i in ids}
    advisor = replay.learn.train(ids, x, y, tags)
    assert not advisor["contextual"] and not advisor["hits"] and not advisor["permit"]
    assert advisor["first_policy"] in ("cold", "fixed")
    assert all(a not in options for a, options in enumerate(advisor["responses"], 1))
    with pytest.raises(ValueError, match="contamination"):
        replay.learn.train(ids, x, {**y, 92: y[56]}, tags)
