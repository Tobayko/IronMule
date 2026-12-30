"""Check treatment of unequal panel sizes, timing tampering and clock boundaries."""

import zlib
from fractions import Fraction
from itertools import islice
from math import nan

import pytest

from lab.portable_gpu import dream_domain123 as domain
from lab.portable_gpu import dream_estimate122 as d
from lab.portable_gpu import dream_panel122 as p


def test_assignment_schedule_and_receipt_split_are_complete():
    assert len(set(p.ALL)) == 10 and set(p.TRAIN).isdisjoint(p.TEST)
    assert [len(list(p.schedule(pin))) for pin in p.ALL] == [120] * 3 + [180] * 6 + [
        198
    ]
    assert list(islice(p.schedule(p.PREFIX), 6)) == [
        (62, 0, i, a, "fixed-k")
        for i, seq in enumerate((("A", "B", "AA"), ("B", "A", "AA")))
        for a in seq
    ]
    with pytest.raises(ValueError, match="unknown receipt"):
        list(p.schedule("unbound"))


def test_held_clock_injection_rejected_even_with_valid_frame_sizes():
    frame = p.CLOCK.pack(*range(1, 42))
    for raw, reason in [
        (frame * 2, "duplicate"),
        (frame[:-1], "missing"),
        (p.CLOCK.pack(nan, *range(1, 41)), "bad measurement"),
    ]:
        with pytest.raises(ValueError, match=reason):
            p.decode(raw)
    for raw in (
        zlib.compress(frame),
        zlib.compress(frame) + b"extra",
        zlib.compress(bytes(2 << 20)),
        zlib.compress(frame)[:-1],
    ):
        with pytest.raises(ValueError, match="foreign timing"):
            d.read(raw)
    with pytest.raises(ValueError, match="training identity"):
        d.freeze([{"n": 110}])


def test_regression_has_a_known_exact_solution_and_rejects_collinear_inputs():
    def samples(pairs):
        return [((Fraction(x), Fraction(y)), Fraction(2 * x - 3 * y)) for x, y in pairs]

    assert d.regression(samples([(1, 0), (0, 1), (3, 2)])) == (Fraction(1, 5), 2, -3)
    with pytest.raises(ValueError, match="singular"):
        d.regression(samples([(2, 1), (4, 2)]))


def test_equal_panel_then_width_weight_independent_of_sample_multiplicity():
    def row(r, n, v):
        return {"receipt": r, "n": n, "loss": dict.fromkeys(d.MODES, v)}

    items = [row(0, 55, 1)] * 70 + [row(0, 110, 5)] + [row(1, 29, 9)] * 3
    assert set(d.summarize(items).values()) == {6}


def test_ordering_in_each_arm_does_not_imply_separated_ranges():
    group = [
        {"receipt": 0, "n": 110, "block": 0, "order": 0, "arm": k, "us": times}
        for k, times in (("A", [1, 2, 5]), ("AA", [2, 3, 6]), ("B", [6, 1, 2]))
    ]
    assert d.contrasts(group) == {"pairs": 2, "ordered": 2, "separated": 1}
    for phantom in (group[:-1], group + [group[0]]):
        with pytest.raises(ValueError, match="arm"):
            d.contrasts(phantom)


def test_overlap_keeps_both_endpoints_and_rejects_invalid_ranges():
    assert domain.window([2, 4, 8, 10, 12], 4, 10) == {
        "below": 1,
        "inside": 3,
        "above": 1,
    }
    with pytest.raises(ValueError):
        domain.window([1], 2, 1)


def test_wrong_grid_j16_or_missing_q4_call_cannot_enter_j8_comparison():
    symbol = domain.costs.prior.device.SPECIALIZATIONS["q4_matrix"][0]
    good = [symbol, [366, 8, 1], [32, 8, 1]]
    batch = {
        "prompt": 110,
        "logits": 2,
        "decode": 0,
        "span_ns": 120,
        "events": [(3 * i, 2, 0) for i in range(39)],
    }
    ref = {"width": 110, "outputs": 2, "span": 120, "clocks": {"q4": 78}}
    assert domain.clocks(batch, [good], ref) == [2] * 39
    for bad in (
        [symbol, [365, 8, 1], good[2]],
        [symbol.replace(", 8,", ", 16,"), *good[1:]],
    ):
        with pytest.raises(ValueError, match="unmatched J8"):
            domain.clocks(batch, [bad], ref)
    with pytest.raises(ValueError, match="incomplete matrix"):
        domain.clocks(batch | {"events": batch["events"][:-1]}, [good], ref)
