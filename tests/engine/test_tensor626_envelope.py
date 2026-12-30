"""Falsify the universal claim at every width, including odd trailing blocks."""

import pytest

from ironmule import expert_tiles
from ironmule.expert_route_envelope import ReaderEnvelope
from ironmule.expert_seam_cost import Layout


def test_every_legal_multiplicity_matches_the_physical_tiling_for_each_basis():
    for k in range(1, 17):
        e = ReaderEnvelope(tuple(int(i == k) for i in range(17)))
        for n in range(1, 257):
            raw = bytes(range(8)) * n if n > 1 else bytes(range(16))
            hist = expert_tiles.from_ranks(raw)
            assert Layout.count(hist).widths[k] == (8 if n > 1 else 16) * e.cost(n)
        assert not e.report()["safe_for_all_counts"]


def test_all_widths_and_no_opportunity_do_not_imply_a_workload_guarantee():
    bad = ReaderEnvelope((0, -41000, -41000, *([128] * 6), *([0] * 8)))
    analysis = bad.report()
    assert analysis["worst"] == {
        "bound": 32768,
        "tight": True,
        "witness": {
            "experts": 256,
            "tokens": 96,
            "multiplicity": 3,
            "issued_delta": 32768,
        },
    }
    assert analysis["first_increase"]["tokens"] == 3
    assert bad.price(expert_tiles.from_ranks(bytes(range(8)) * 16)) == 0
    assert bad.price(expert_tiles.from_ranks(bytes(range(8)) * 17)) == 1024
    safe = ReaderEnvelope((0, -41000, -41000, *([0] * 14)))
    assert safe.report()["safe_for_all_counts"] and safe.report()["worst"]["bound"] == 0
    for v in [(1,) * 17, (False,) * 17, (0,) * 16, (0,) * 18]:
        with pytest.raises(ValueError):
            ReaderEnvelope(v)
