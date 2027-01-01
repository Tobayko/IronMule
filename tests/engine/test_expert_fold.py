"""What can folding remove, and can it silently change the measurement domain?"""

from collections import Counter
from copy import deepcopy

import pytest

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from lab.portable_gpu import expert_fold_review as review


def test_edges_of_folding_keep_padding_expert_identity_and_grid_ownership():
    """An incomplete tail must not overwrite an adjacent expert, including expert zero."""
    for size in (2, 8, 9, 15, 16, 17, 26, 55, 149, 255, 256, 257, 512):
        routes = bytes(x for i in range(size) for x in (0, 3, 5, 6, 8, 10, 255, 11 + i % 23))
        row = expert_tiles.from_ranks(routes)
        original, candidate = review.parity.layout(row)
        counts, _ = review.costs.count(row)
        assert len(original) == len(candidate) == counts["original_grid"]
        assert counts["original_lanes"] == counts["candidate_lanes"]
        if not 9 <= size <= 256:
            assert original == candidate and counts["weight_bytes_removed"] == 0
            continue
        owners = Counter(x for x in candidate if x is not None)
        assert owners == Counter({i: (n + 15) // 16 for i, n in enumerate(row) if n})
        for owner in owners:
            positions = [i for i, x in enumerate(candidate) if x == owner]
            assert positions == list(range(positions[0], positions[-1] + 1, 2))
        removed = sum((n + 7) // 8 for n in row) - owners.total()
        assert removed > 0 and counts["weight_bytes_removed"] == removed * cache.ROWS * cache.SLAB_BYTES


def test_impossible_histogram_and_partial_router_output_fail_before_scoring():
    for row in ((9,) * 8 + (0,) * 247, (9,) * 7 + (1,) + (0,) * 248,
                (8,) * 7 + (True,) * 8 + (0,) * 241):
        with pytest.raises(ValueError):
            review.parity.layout(row)
    with pytest.raises(ValueError):
        expert_tiles.from_ranks(bytes(8))


def test_a_strided_issue_order_can_reverse_the_cache_result():
    """The veto survives a favorable result in each of the four original schedules."""
    _, row = list(review.cross.synthetic(lengths=(30,), seeds=(96821,)))[1]
    result = review.parity.losses(row)
    assert all(max(result[order]) <= 0 for order in cache.SCHEDULES)
    assert result["8"] == [-128, 16, 0, 0, 0]
    doc = review.records()
    brief = review.brief(doc)
    assert brief["parity_cache_regressions"]["8"] == 111
    assert not brief["adopt"] and not brief["g2"] and brief["device_time"] is None


def test_swapped_build_missing_fault_and_substituted_device_code_are_refused():
    doc = review.records()
    probe = deepcopy(doc["consumer"])
    probe["ptx"]["fold"]["source"] = probe["ptx"]["wide"]["source"]
    with pytest.raises(ValueError, match="PTX"):
        review.check_consumer(probe, doc["images"])
    del doc["consumer"]["negative"]["mask"]
    with pytest.raises(ValueError, match="controls"):
        review.check_consumer(doc["consumer"], doc["images"])
    entries = doc["images"]["parity"]["code"]["fold_parity"]["entries"]
    entries[review.checks.ENTRY]["text"] = "0" * 64
    with pytest.raises(ValueError, match="consumer changed"):
        review.checks.check_union(doc["images"])


def test_forecast_drift_and_tied_decisions_cannot_enable_selection():
    """Check all allocation baselines on the frozen workload before corrupting a prediction."""
    data = review.records()
    maps = review.read(review.build.FOLD_MAPS, review.build.FOLD_PIN)
    score = review.advice.compare(data["prior"], maps["transfer"])
    assert review.encode(score) == review.encode(data["score"])
    assert score["best_error"] and not score["strict_selection_gain"] and not score["selection_enabled"]
    assert score["qualified_improvements"] is None and not score["time_matched"]
    data["prior"]["prediction"][1]["estimates"]["marginals"] += 1
    with pytest.raises(ValueError, match="predictions"):
        review.advice.compare(data["prior"], maps["transfer"])
