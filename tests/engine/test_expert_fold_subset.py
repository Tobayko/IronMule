"""What makes a deletion safe in a fixed-order cold LRU model?"""

from itertools import permutations

import pytest

from ironmule import expert_locality as cache
from lab.portable_gpu import expert_fold_distance as dist
from lab.portable_gpu import expert_fold_route as route
from lab.portable_gpu import expert_fold_subset_review as review


def test_a_safe_projection_can_be_checked_in_every_small_issue_order():
    # Keep one repeated key intact, collapse another and leave one hole.
    a = (0, 0, 1, 1, 1, 2, None)
    b = (0, None, 1, 1, 1, 2, None)
    assert dist.certificate(a, b) == 1
    for order in permutations(range(len(a))):
        x, y = [tuple(s[i] for i in order if s[i] is not None) for s in (a, b)]
        for size in (1, 2, 3):
            assert cache.misses(y, size) <= cache.misses(x, size)


def test_removing_an_intermediate_hit_can_make_one_extra_miss():
    # A subsequence alone is insufficient. Losing a reuse can evict A.
    x = (0, 1, 0, 2, 0)
    y = (0, 1, None, 2, 0)
    assert cache.misses(x, 2) == 3
    assert cache.misses([k for k in y if k is not None], 2) == 4
    with pytest.raises(ValueError, match="reuse distance"):
        dist.certificate(x, y)
    for altered in ((0, 1, 2, 0, 0), (0, None, 0, 2, 0), (False, 1, 0, 2, 0)):
        with pytest.raises(ValueError):
            dist.certificate(x, altered)


def test_one_fewer_active_descriptor_only_for_two_live_narrow_tiles():
    # Multiples of eight can have an empty tail in addition to two seams.
    # Start subsequent experts off the grid boundary by one position.
    for n in (8, 9, 15, 16, 17, 26, 55, 149, 256, 257):
        for hot in (1, 8, 9, 11, 16, 17):
            if n < hot:
                continue
            row = (1, hot, n - 1, n - hot) + (n,) * 6 + (0,) * 246
            before, after = dist.layout(row)
            expected = sum(9 <= k <= 16 for k in row) if 9 <= n <= 256 else 0
            assert dist.certificate(before, after) == expected
            assert after.count(1) == (1 if n <= 256 and 9 <= hot <= 16 else before.count(1))


def test_a_different_traversal_is_an_explicit_counterexample():
    result = dist.challenge()
    assert result["changed_order_loss"] > 0
    assert all(result[k][0] >= result[k][1] for k in ("linear", "row_first"))


def test_the_new_producer_requires_the_exact_consumer_and_retains_lost_savings():
    doc = review.previous.read(review.DATA, review.PIN)
    review.validate(doc["build"])
    result = review.brief(doc)
    assert result["scenarios"] == 798 * 8 * 5 and not result["losses"]
    assert result["reordered"]["changed_order_loss"] == 112
    for group in result["work"].values():
        assert group["full"] < group["subset"] < group["stock"]
        assert group["forgone"] == group["subset"] - group["full"]
    assert result["device_time"] is None and not result["g2"] and not result["launch_authorized"]
    doc["build"]["image"]["entries"][review.check.ENTRY]["registers"] -= 1
    with pytest.raises(ValueError, match="different consumer"):
        review.validate(doc["build"])


def test_host_selection_binds_the_subset_and_cannot_authorize_a_device_run(tmp_path):
    path = review.base.ROOT / "q4k-expert-dispatch-20270101.json"
    pin = "e1a76c7fdb217c44325495819a9dcab323da919938dc89416672a0429239c3ce"
    data = review.previous.read(path, pin)
    assert data["subset"] == review.PIN
    assert data["runtime"] == route.RUNTIME
    assert data["compiler"] == review.base.tools.TOOLS and data["linker_driver"] == review.base.tools.CXX
    assert set(data["spans"]) == {"ACTIVATION", "CHOOSE", "CONFIGURATION", "FINAL", "PREDICATE", "STRIDES", "WIDTH"}
    assert data["counts"] == {"selected": 248, "ordinary": 264, "rejected": 42 * 248}
    assert data["faults"] == {str(i): "assertion" for i in range(43, 49)}
    assert data["synthetic_metadata"] is True
    for key in ("launch_authorized", "serving_authorized", "gpu_execution", "gpu_timing", "g2"):
        assert data[key] is False
    forged = tmp_path / "forged.json"
    forged.write_bytes(route.encode({**data, "gpu_execution": True}))
    with pytest.raises(ValueError, match="evidence digest"):
        review.previous.read(forged, pin)
