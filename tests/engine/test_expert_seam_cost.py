"""Test the producer terms and the tight conditional instruction bound."""

import random
from dataclasses import replace

import pytest

from ironmule import expert_seam_cost as cost
from ironmule import expert_tiles
from ironmule.expert_frontier import Frontier, Work
from lab.portable_gpu import dream_lanes510_verify as oracle


def original():
    return Frontier(
        Work(-1216, -1344, 0),
        Work(320, -3008, -882400),
        Work(384, -2944, -863936),
        Work(0, 0, 18464),
    )


def test_two_sites_do_not_suffice_for_all_valid_rates():
    rule = cost.target(original())
    assert (rule.single_max, rule.pair_max, rule.unit, rule.sites) == (
        -540,
        1082,
        512,
        3,
    )
    assert (rule.witness, rule.deficit) == (8552, 360)
    for n in (1, 8, 16):
        h = expert_tiles.from_ranks(bytes(range(8)) * (16 * n))
        f = cost.price(h, original())
        assert f.layout.single == 0 and f.layout.paired == 8 * n
        assert f.extra_pair_sites == (3 if n == 1 else 1)
        rule.verify(f)
    with pytest.raises(ValueError):
        replace(rule, sites=2).verify(
            cost.price(expert_tiles.from_ranks(bytes(range(8)) * 16), original())
        )


def test_reject_untight_claims_and_a_regression_on_singles():
    # A large additional charge only at nine invalidates the 16-column witness.
    curve = original()
    with pytest.raises(ValueError):
        cost.target(replace(curve, nine=Work(900, -3008, -882400)))
    with pytest.raises(ValueError):
        cost.target(replace(curve, single=Work(-676, -1344, 0)))


def test_disjoint_seam_geometry_agrees_with_two_full_site_models():
    rng = random.Random(18777)
    curve = original()
    rule = cost.target(curve)
    seen = set()
    for n in (2, 8, 9, 10, 15, 16, 17, 26, 29, 32, 55, 64, 127, 128, 255, 256):
        for size in (8, 13, 31, 256):
            sample = bytes(j for _ in range(n) for j in rng.sample(range(size), 8))
            hits = expert_tiles.from_ranks(sample)
            pred = cost.price(hits, curve)
            plain, tagged = (
                oracle.issue_model(hits, b)[1].total() for b in (False, True)
            )
            assert tagged - plain == pred.layout.writer
            assert pred.strict_margin == -pred.issued - 1
            assert pred.extra_pair_sites <= rule.sites
            seen.add(pred.extra_pair_sites)
            rule.verify(pred)
            with pytest.raises(ValueError):
                replace(pred.layout, seam_owners=True)
    assert seen == {0, 1, 2, 3}


def test_identity_and_disjoint_widths_are_required():
    a = cost.price(expert_tiles.from_ranks(bytes(range(8)) * 16), original())
    b = cost.price(expert_tiles.from_ranks(bytes(range(128))), original())
    with pytest.raises(ValueError):
        replace(a, boundary=b.boundary)
    with pytest.raises(ValueError):
        replace(a.layout, widths=a.layout.widths[:-1])
    with pytest.raises(ValueError):
        cost.price((9,) * 7 + (1,) + (0,) * 248, original())
    assert b.boundary.pairs == 0 and b.issued < 0
