"""Pin strict sign, extrapolation and producer accounting at the route boundary."""

from dataclasses import replace

import pytest

from ironmule.expert_frontier import ZERO, Boundary, Frontier, Work
from ironmule.expert_tiles import from_ranks


def observations():
    return (
        (ZERO,)
        + (Work(-1216, -1344, 0),) * 8
        + (Work(320, -3008, -882400),)
        + tuple(Work(384, -2944, -863936 + 18464 * i) for i in range(7))
    )


def test_hot_route_counterexample_and_writer_cliff():
    f = Frontier.fit(observations())
    b = f.project(from_ranks(bytes(range(8)) * 16))
    assert b.reader == Work(3072, -23552, -6025216) and b.singles == 0 and b.pairs == 8
    assert b.sites(ZERO) == 1
    assert b.sites(Work(1023, 0, 0)) == 1 and b.sites(Work(1024, 0, 0)) == 2
    assert b.with_writer(b.writer_ceiling()) == Work(-1, -1, -1)
    assert b.sites(b.writer_ceiling()) == 0
    assert b.sites(b.writer_ceiling().combine(Work(1, 0, 0))) == 1
    plain = f.project(from_ranks(bytes(range(128))))
    assert plain.reader == Work(-1216 * 128, -1344 * 128, 0)
    assert plain.sites(ZERO) == 0 and plain.sites(Work(1216 * 128, 0, 0)) is None
    assert plain.writer_ceiling().requested == -1


def test_repeated_nine_and_ten_need_different_charges():
    f = Frontier.fit(observations())
    assert f.estimate({0: 9, 9: 1, 10: 2, 13: 2, 16: 1, 8: 1, 1: 1}) == Boundary(
        2, 6, 1, 17, Work(-192, -20416, -882400 - 5 * 863936 + 12 * 18464)
    )
    assert f.project(from_ranks(bytes(range(8)) * 9)).reader.issued == 8 * 320


def test_fit_rejects_non_affine_tail_and_forged_width():
    base = observations()
    for i, rec in enumerate(base):
        broken = base[:i] + (replace(rec, requested=rec.requested + 1),) + base[i + 1 :]
        with pytest.raises(ValueError):
            Frontier.fit(broken)
    f = Frontier.fit(base)
    for shapes in (
        {},
        {0: 12},
        {True: 2},
        {1: 1.0},
        {1: 0},
        {17: 1},
        {3: True},
        {-1: 5},
    ):
        with pytest.raises(ValueError):
            f.estimate(shapes)
    with pytest.raises(ValueError):
        f.estimate({1: 2}).sites(None)
    with pytest.raises(ValueError):
        Work.from_counts(
            {"issued": True, "enabled": 0, "global_input": 1},
            {"issued": 1, "enabled": 1, "global_input": 1},
        )
