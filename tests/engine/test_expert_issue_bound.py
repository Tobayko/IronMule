"""Envelope soundness on realisable endpoint and adversarial traffic."""

import pytest

from ironmule import expert_tiles
from ironmule.expert_issue_bound import Envelope
from ironmule.expert_seam_cost import Layout


def prior():
    return (0,) + (-1216,) * 8 + (320,) + (384,) * 7


def test_old_regression_and_false_uniform_claims():
    assert Envelope(prior()).assess()["examples"] == {"8": -4408, "16": 8552}
    assert Envelope(prior()).global_upper is None
    assert Envelope(prior()).assess()["counterexample"]
    for d in (prior()[1:], (1, *prior()[1:]), (0, False, *prior()[2:]), list(prior())):
        with pytest.raises(ValueError):
            Envelope(d)
    # A rare bad width invalidates the bound even when both endpoint
    # witnesses improve and every seen workload is favourable.
    uncommon = Envelope((0,) + (-1216,) * 10 + (400,) + (-2800,) * 5)
    assert not uncommon.assess()["strict"] and not uncommon.assess()["counterexample"]
    assert uncommon.price(expert_tiles.from_ranks(bytes(range(8)) * 11)) > 0


def test_full_domain_counts_respect_tight_synthetic_ceiling():
    delta = Envelope((0,) + (-1216,) * 8 + (-2700,) * 8)
    assert delta.assess()["tight"] and delta.global_upper == -4408
    for length in range(2, 257):
        for step in (0, 1, 7, 23):
            ranks = bytes(
                (row * step + i * 17) % 256 for row in range(length) for i in range(8)
            )
            hits = expert_tiles.from_ranks(ranks)
            layout = Layout.count(hits)
            assert delta.price(hits) <= delta.upper(layout) <= delta.global_upper
