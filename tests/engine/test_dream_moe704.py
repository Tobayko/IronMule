"""Block contamination of the Q4_K timing forecast, including retried shapes."""

from dataclasses import replace
from math import fsum

import pytest

from lab.portable_gpu import dream_moe704_predict as p


def test_nonnegative_fit_holds_all_three_stationary_cases():
    assert p.affine(((1, 8), (2, 5), (3, 2))) == (5.0, 0.0)
    assert p.affine(((1, 1), (2, 5))) == (0.0, 11 / 5)
    assert p.affine(((1, 5), (3, 9), (3, 9))) == pytest.approx((3, 2))
    fixed = ((2, 3), (2, 5))
    a, b = p.affine(fixed)
    assert a >= 0 and b >= 0 and a + b * 2 == 4
    with pytest.raises(ValueError):
        p.affine(((1, 0), (2, 3)))


def test_all_arms_ignore_held_times_and_disallow_unbound_markers():
    markers = tuple(
        p.Marker(p.sha(p.encode([seed, i])), seed, n, 1, "e" * 64, "a" * 64)
        for seed in (p.WARM, p.HELD)
        for i, n in enumerate([20] * 12 + [60] * 13 + [55] * 4 + [110] * 6)
    )
    counts = (4,) * 8 + (0,) * 248
    b = p.batch(4, "b" * 64)
    priors = tuple(
        p.routes.learn(p.EXCERPT, p.PROJECTION, i, ((b, counts),)) for i in range(3)
    )
    archive = [(b.workload, i, 4, 8, 8) for i in range(3)]

    def train(markers, times):
        return p.predict(markers, times, priors, archive, 768_000_000_000)

    times = {m.key: 7000 + 100 * m.tokens for m in markers if m.training}
    output = train(markers, times)
    assert len(output["forecast"]) == 70
    assert all(r["foreign"] for r in output["shape"]["110"]["by_layer"])
    assert all(
        output["forecast"][k.key]["tokens"] == 7000 + 100 * k.tokens for k in markers
    )
    assert fsum(output["fit"]["tiles"]) >= 0
    for extra in (markers[-1], markers[35], markers[28]):
        with pytest.raises(ValueError):
            train(markers, times | {extra.key: 101})
    for changes in (
        {"key": markers[0].key},
        {"key": b.workload},
        {"device": "2" * 64},
        {"seed": p.WARM},
        {"protocol": "5" * 64},
    ):
        with pytest.raises(ValueError):
            train((*markers[:-1], replace(markers[-1], **changes)), times)
