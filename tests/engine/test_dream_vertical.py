"""Protect exact packing, controls, learning splits and budget accounting."""

import itertools
from fractions import Fraction

import pytest

from lab.portable_gpu import dream_vertical305 as replay

score = replay.score
learn = score.learn
M = learn.M
d = M.design
v = M.verify


def test_generated_block_cover_is_minimal_without_padding():
    for limit in (1, 4):
        for n in range(9):
            tiles = d.cover(n, limit)
            sizes = (1,) if limit == 1 else (1, 2, 4)
            assert all(t in sizes for t in tiles) and sum(tiles) == n
            assert not any(
                sum(path) == n
                for k in range(len(tiles))
                for path in itertools.product(sizes, repeat=k)
            )
    for value in (True, 9, -1):
        with pytest.raises(ValueError):
            d.cover(value, 4)
    singleton = bytes(range(16))
    dense = bytes(range(8)) * 9
    assert d.data.shape(singleton)["live"] == [16, 0, 0, 0, 0, 0, 0, 0]
    assert d.data.shape(dense)["live"] == [8, 0, 0, 0, 0, 0, 0, 8]
    with pytest.raises(ValueError, match="expert"):
        d.data.shape(singleton[:-1] + singleton[-2:-1])


def test_generated_layout_oracle_is_bijective_at_all_word_boundaries():
    import numpy as np

    # Distinct values for each source word, including final rows and groups.
    source = np.arange(d.data.WEIGHTS // 4, dtype="<u4").reshape(-1, 16, 288)
    expected = np.stack([source[:, i, :] for i in range(16)], axis=-1)
    assert d.data.layouts(source.tobytes()) == replay.sha(expected.tobytes())
    assert d.data.layouts(source[:, ::-1, :].tobytes()) != replay.sha(
        expected.tobytes()
    )
    with pytest.raises(ValueError, match="extent"):
        d.data.layouts(b"\x00" * 144)


def test_dual_order_rotation_covers_exactly_the_preregistered_calls():
    visits = {}
    for t in d.ROUNDS:
        calls = list(v.schedule(t))
        assert len(calls) == 57 * 96
        for offset in range(0, len(calls), 57):
            panel = calls[offset][0]
            batch = calls[offset : offset + 57]
            assert batch[:9] == [(panel, q, -1, -1, -1, q) for q in range(9)]
            seen = set()
            for k in range(9, 57, 3):
                group = batch[k : k + 3]
                i, j, o = group[0][:3]
                assert i == panel and j > 0
                roles = ((0, 1, 2), (1, 0, 2))[o]
                assert group == [
                    (i, j, o, h, r, j if r == 1 else 0) for h, r in enumerate(roles)
                ]
                seen.add((j, o))
            assert len(seen) == 16
            visits.setdefault(panel, set()).add(t)
    assert visits == {i: set(d.ROUNDS) for i in range(96)}
    assert len(set(learn.EVALUATE).intersection(M.TRAIN)) == 0
    assert set(M.SMALL) < set(M.TRAIN)
    assert len(set(M.TRAIN) | set(learn.EVALUATE)) == 96
    with pytest.raises(ValueError):
        list(v.schedule(True))


def test_a_single_thread_tie_vetoes_even_unanimous_median_gains():
    setup = {name: {"total": {"max": 500}} for name in ("wall", "thread")}
    runs = {
        trial: {
            (3, 1, o, r): ((100, 99) if r != 1 else (50, 49))
            for o in range(2)
            for r in range(3)
        }
        for trial in d.ROUNDS
    }

    def inspect():
        slots = M.base.comparisons(runs, 3, n_arms=1, rounds=d.ROUNDS)[0]
        return M.detail(runs, 3, 1, slots, setup)

    before = inspect()
    assert before["score"] == 500000 and before["pack_crossover"] == 11
    runs[9][3, 1, 1, 1] = (99, 99)
    result = inspect()
    assert result["median_win"] and result["score"] == 0 and not result["strict"]
    assert result["lost_triples"] == [0, 1]
    assert replay.post.faults(runs, 3, 0) == [[9, 1, 2]]
    assert result["cost_ns"] - before["cost_ns"] == 49


def test_exact_cpu_model_matches_ridge_normal_equations_on_dependent_features():
    # Test the fraction-free algorithm against the normal equations directly.
    x = [[2 * i, i, 1024, i * i] for i in range(1, 13)]
    y = [[1000 * i - 300, i * i, 10 * i, 10000 - 66 * i] for i in range(1, 13)]
    fitted = learn.solve(x, y)
    assert fitted == learn.solve(x[::-1], y[::-1])
    n = len(x)
    for target in range(4):
        weights = [
            Fraction(int(row[target]), int(fitted["den"])) for row in fitted["weights"]
        ]
        bias = (
            fitted["sy"][target]
            - sum(a * b for a, b in zip(weights, fitted["sx"], strict=True))
        ) / n
        err = [
            bias + sum(a * b for a, b in zip(weights, row, strict=True)) - obs[target]
            for row, obs in zip(x, y, strict=True)
        ]
        assert sum(err) == 0
        for k, w in enumerate(weights):
            assert (
                sum(a * row[k] for a, row in zip(err, x, strict=True))
                + (1024**2 // 4) * w
                == 0
            )
    assert learn.predict(fitted, [0] * 4, 0) == learn.predict(fitted, [1024] * 4, 0)
    with pytest.raises(ValueError, match="leakage"):
        learn.fit([{"panel": i} for i in M.TRAIN[:-1] + (72,)], {}, M.TRAIN)


def test_budget_comparison_charges_failed_and_censored_attempts_once():
    arms = [
        {"score": 0, "strict": False, "cost_ns": M.CAP - 1},
        {"score": 100, "strict": True, "cost_ns": 2},
        {"score": 50, "strict": True, "cost_ns": 1},
    ]
    assert len(score.PAIRS) == len(set(score.PAIRS)) == 56
    assert all(a != b for a, b in score.PAIRS)
    blocked = score.replay(arms, [0, 1], 2)
    assert (
        blocked["hit"] == 0
        and blocked["overrun"] == 1
        and blocked["charged_ns"] == M.CAP
    )
    assert blocked["spent_ns"] == M.CAP + 1 and blocked["regret"] == 100
    exact = score.replay(arms, {"first": 0, "on_win": 1, "on_veto": 2}, 2)
    assert (
        exact["first_ns"] == M.CAP
        and exact["winner"] == 2
        and exact["first_attempt"] == 2
    )
    first = score.replay(arms, [1, 0], 2)
    assert (
        first["first_attempt"] == 1 and first["first_ns"] == 2 and first["overrun"] == 1
    )
    assert score.summary([first, blocked])["ns_per_hit_including_failures"] == 2 * (
        M.CAP + 1
    )
    with pytest.raises(ValueError, match="invalid policy"):
        score.replay(arms, [1, 1], 2)


def test_no_hidden_authority_from_another_study_or_relabelled_result():
    with pytest.raises(ValueError, match="unfrozen"):
        score.evaluate([], {"permit": True, "cases": []})
    with pytest.raises(ValueError, match="routing"):
        learn.context(
            {
                "tokens": 8,
                "live": [8] * 8,
                "tiles": 64,
                "experts": 128,
                "pairs": 1,
                "max": 8,
            }
        )
    with pytest.raises(ValueError, match="unknown panel"):
        d.data.unpack({"permit": True}, b"")
    with pytest.raises(ValueError, match="wrong input"):
        v.parse(b"IMT299.", {}, 1, True)
