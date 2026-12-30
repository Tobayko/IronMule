"""Attacks on the width diagnosis, frozen policy, compiler and evidence boundaries."""

from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from lab.portable_gpu import dream_tile_branch as branch
from lab.portable_gpu import dream_tile_transfer as transfer

memory = branch.memory
build = memory.build
gen = build.gen
review = memory.review
predict = memory.predict
panel = memory.study.panel


@pytest.mark.parametrize("n", (26, 55, 298))
def test_expert_ownership_reconstructed_against_slot_lists(n):
    rng = Random(n)
    # Include 255 and concentrate on eight experts in a second pass.
    for constant in (False, True):
        ids = bytes(
            x
            for _ in range(n)
            for x in (range(248, 256) if constant else rng.sample(range(256), 8))
        )
        width = 16 if n == 298 else 8
        table, hist = predict.table(ids)
        assert len(table) == 256 + 8 * n // width
        histogram = Counter()
        for e in range(256):
            positions = [i for i, t in enumerate(ids) if t == e]
            by_range = sorted(
                (lo, hi) for owner, lo, hi, pad in table if owner == e and lo < hi
            )
            index = 0
            for lo, hi in by_range:
                assert lo == sum(x < e for x in ids) + index
                assert hi - lo == min(width, len(positions) - index)
                histogram[hi - lo] += 1
                index += hi - lo
            assert index == len(positions)
        assert hist[1:] == [histogram[i] for i in range(1, width + 1)]
        if width == 8:
            with pytest.raises(ValueError):
                predict.sample(hist)
        else:
            assert predict.sample(hist) == [sum(hist[1:9]), sum(hist[1:])]


@pytest.mark.parametrize(
    "bad", [bytes(2384), bytes(range(8)) * 297, [256] * 2384, bytearray(range(8)) * 298]
)
def test_bad_ranks_or_shape(bad):
    with pytest.raises(ValueError):
        predict.table(bad)


def test_live_width_exact_boundary_and_negative_controls():
    # 149 experts with exactly 16 slots and none eligible.
    counted = predict.table(bytes(range(149)) * 16)[1]
    assert predict.sample(counted) == [0, 149]
    h = counted.copy()
    h[0] -= 1
    h[16] -= 1
    h[7] = h[9] = 1
    assert predict.sample(h) == [1, 150]
    h[7] = h[9] = 0
    h[8] = 2
    assert predict.sample(h) == [2, 150]
    h[8] = True
    with pytest.raises(ValueError):
        predict.sample(h)


def test_pair_holdout_rejects_spurious_layer_and_accepts_repeated_contrast():
    a = [[1, 10], [5, 10], [9, 10]]
    assert transfer.forecast([a, a])["model"] == "layer"
    assert transfer.forecast([a, a[::-1]])["model"] == "pooled"
    with pytest.raises(ValueError):
        transfer.forecast([a])
    with pytest.raises(ValueError):
        transfer.forecast([a, [[1, 0]] * 3])
    with pytest.raises(ValueError):
        predict.predict({"next": {}}, b"untrusted")


def test_one_query_without_looking_at_unrevealed_or_future_results():
    prior = [Fraction(1, 2)] * 3
    rows = [[[7, 8], [6, 8], [5, 8]] for _ in range(6)]
    result = review.replay(rows, prior)
    assert result["queries"] == 6
    for method, trail in result["visits"].items():
        changed = [
            [[k if b == trail[t][0] else 0, n] for b, (k, n) in enumerate(r)]
            for t, r in enumerate(rows)
        ]
        assert review.replay(changed, prior)["visits"][method] == trail
        for t in range(6):
            different = rows[:t] + [[[1, 2]] * 3] * (6 - t)
            assert (
                review.replay(different, prior)["visits"][method][t][0] == trail[t][0]
            )
    for g in result["groups"]:
        assert Fraction(g["mean"]["uniform"]) == Fraction(3, 4)
        assert g["sequences"] == len(list(product(range(3), repeat=6)))
    with pytest.raises(ValueError):
        review.choose([(0, 0)] * 6, prior)
    with pytest.raises(ValueError):
        review.replay(rows[:-1], prior)


def test_null_prior_cannot_earn_credit_or_authority():
    rows = [[[1, 2]] * 3] * 6
    replay = review.replay(rows, [Fraction(1, 2)] * 3)
    assert not replay["prior_supported"]
    assert all(g["random_at_least_dream"] == 729 for g in replay["groups"])
    assert branch.order_check(rows, [Fraction(1, 2)] * 3)["tied"] == 36
    report = {
        "groups": [{}, {}],
        "mixed_width_changes": 0,
        "timing_eligible": False,
        "replay": replay,
        "forecast_supported": True,
        "stable_paths": True,
    }
    result = review.decide(report)
    assert result["selection_prior_retired"] and not any(
        result[k] for k in memory.p.plan.DENY
    )
    assert not result["next"]["allow_payment"] and not result["next"]["execute"]
    with pytest.raises(ValueError):
        branch.derive(result, {}, {})


def test_reader_order_swap_incomplete_or_duplicate_slots_blocked():
    assert len(set(panel.jobs(True))) == 24
    assert list(panel.jobs(False)) == list(panel.jobs(True))
    with pytest.raises(ValueError):
        review.reconcile([], [])
    call = {"slot": 0, "trace": {"layers": [{"ids": "01"}] * 3}}
    with pytest.raises(ValueError):
        predict.ids([{"calls": [call]}] * 2)
    with pytest.raises(ValueError):
        predict.copy([{"calls": [call]}, {"calls": [{**call, "slot": 1}]}])


def test_codegen_rejects_unpinned_header_and_never_redirects_j8():
    with pytest.raises(ValueError):
        gen.generate(b"other upstream", gen.MODES[0])
    with pytest.raises(ValueError):
        gen.program("stock")
    assert len({gen.program(k) for k in gen.MODES}) == 4
    guard = gen.launch()
    for expr in (
        "args.ntj == 405",
        "% 16 == 0",
        "cc == 860",
        "args.stride_sample_y == (args.ncols_dst / 8) * 576",
        "J == 16",
        "!fallback",
        "im_width_mmq<16>",
    ):
        assert guard.count(expr) == 1
    assert guard.count("args.ncols_dst == 2384") == 2
    assert guard.count("im_width_mmq<16>") == 1
    assert "<8>" not in guard


def test_changed_stock_j8_or_duplicate_symbol_invalidates_integrated_build():
    stock = {str(i): str(i + 1) for i in range(128)}
    j8 = build.binding.live.SYMBOL
    data = {**stock, gen.SYMBOL: "new", j8: build.binding.J8}
    assert build.verify(data, stock, "async8", True) == "new"
    for mutation in (
        {"0": "moved"},
        {j8: "missing"},
        {gen.SYMBOL: "1"},
        {gen.SYMBOL: build.binding.J8},
        {"extra": "unknown"},
    ):
        with pytest.raises(ValueError):
            build.verify({**data, **mutation}, stock, "async8", True)


def test_lost_async_wait_cannot_hide_behind_another_kernel():
    marker = (".entry " + gen.SYMBOL[6:] + "(").encode()
    phase = (
        b"cp.async.cg cp.async.commit_group cp.async.wait_group 0 bar.sync bar.sync "
    )
    body = marker + phase * 4 + b"mma.sync.aligned.m16n8k32 " * 24
    assert build.instructions(body, "async8")["bar.sync"] == 8
    for bad in (
        body + body,
        body + b"st.local",
        body.replace(b"wait_group", b"ignored", 1)
        + b".entry other( cp.async.wait_group 0",
    ):
        with pytest.raises(ValueError):
            build.instructions(bad, "async8")


def test_invalid_holdout_rejected_before_first_score(monkeypatch):
    def forbidden(*args):
        pytest.fail("computed a loss before checking the other fold")

    monkeypatch.setattr(predict, "loss", forbidden)
    for r in ([[1, 0]] * 3, [[True, 1]] * 3, [[3, 2]] * 3, [[0, 406]] * 3):
        with pytest.raises(ValueError):
            transfer.forecast([[[1, 2]] * 3, r])


def test_repeated_inputs_cannot_hide_a_bad_group():
    d = transfer.calibration(
        Fraction(3, 5), [[[11, 20]] * 3, [[10, 20]] * 3, [[12, 20]] * 3]
    )
    assert d["tie_with_half_at"] == "11/20"
    assert d["losses_vs_half"] == [0, 1]
    assert Fraction(d["loss"]) == Fraction(d["within_pair"]) + Fraction(
        d["squared_bias_by_pair_mean"]
    )
    with pytest.raises(ValueError):
        transfer.assess({"next": {"execute": True}}, {}, {}, {})
