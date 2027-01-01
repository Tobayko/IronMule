"""What can and cannot be inferred by grouping the old MoE descriptors?"""

from collections import Counter
from itertools import product

import pytest

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from lab.portable_gpu import expert_order_cuda as code
from lab.portable_gpu import expert_order_emit as emit
from lab.portable_gpu import expert_order_review as check
from lab.portable_gpu import expert_order_search as search
from lab.portable_gpu import expert_order_study as study


def _tokens(n):
    return bytes((7 * i + j) % 256 for i in range(n) for j in range(8))


def test_permutation_covers_both_eligible_widths_including_the_final_partial_tile():
    """Compare addresses to independently sorted complete descriptors, including empty tails."""
    for n in (2, 7, 26, 55, 110, 149, 255, 256, 257, 298, 511, 512):
        counts = expert_tiles.from_ranks(_tokens(n))
        for width in (8, 16):
            table = cache.slots(counts, width)
            assert len(table) == 256 + (n * 8 + width - 1) // width
            assigned = [i for _, a, b in table for i in range(a, b)]
            assert sorted(assigned) == list(range(n * 8))
            stock = tuple(e if a < b else None for e, a, b in table)
            packed = cache.adjacent(stock, width, n)
            assert packed == tuple(e if a < b else None for e, a, b in sorted(table))
            assert Counter(stock) == Counter(packed)
            assert list(stock) == study.routes.map_counts(counts, width)


def test_empty_is_not_expert_zero_and_wrong_tail_cannot_target_another_expert():
    counts = (55,) * 8 + (0,) * 248
    stock = tuple(e if a < b else None for e, a, b in cache.slots(counts, 8))
    assert cache.adjacent(stock, 8, 55).count(0) == 7
    for changes in ({0: None}, {0: False}, {55: 1}, {55: True}, {54: 256}, {10: 12}):
        corrupted = tuple(changes.get(i, v) for i, v in enumerate(stock))
        with pytest.raises(ValueError):
            cache.adjacent(corrupted, 8, 55)
    with pytest.raises(ValueError):
        cache.adjacent(stock[:-1], 8, 55)


def test_lru_estimate_matches_stack_distance_for_every_three_symbol_word_of_length_six():
    for word in product(range(3), repeat=6):
        for size in (1, 2, 3):
            previous = {}
            expected = 0
            for i, tag in enumerate(word):
                if tag not in previous or len(set(word[previous[tag] + 1:i])) >= size:
                    expected += 1
                previous[tag] = i
            assert cache.misses(word, size) == expected
    with pytest.raises(ValueError):
        cache.misses((0, 0), False)


def test_hardware_specific_sources_are_not_inferred_from_an_arbitrary_filename():
    with pytest.raises(ValueError, match="descriptor source"):
        code.index_program(b"forged", code.ADJACENT)
    with pytest.raises(ValueError, match="dispatch"):
        code.generate(b"other", b"unbound", code.STOCK)
    with pytest.raises(ValueError, match="anchor"):
        code._once("two two", "two", "one")
    with pytest.raises(ValueError, match="census"):
        list(study.assignments({"holdout": []}))


def test_search_cannot_train_on_holdouts_or_reassign_an_empty_expert():
    """Zero-count experts next to active tails must stay empty, even under a swap."""
    with pytest.raises(ValueError, match="discovery only"):
        search.train({"old_pairs": [], "train": [], "holdout": []})
    for bad in ((True, False), (1, True), (64, 1)):
        with pytest.raises(ValueError):
            cache.Rule(*bad)
    for n, width in ((2, 8), (55, 8), (257, 16), (512, 16)):
        counts = search.synthetic(n, search.SEEDS[0], "skewed")
        stock = tuple(study.routes.map_counts(counts, width))
        before = cache.adjacent(stock, width, n)
        for pivot, enabled in product((None, 0, 64, 128, 192, 256), (True, False)):
            after = cache.place(stock, width, n, cache.Rule(pivot, enabled))
            offset = 0
            for expert in range(256):
                length = 1 + stock[:-256].count(expert)
                end = offset + length
                assert Counter(before[offset:end]) == Counter(after[offset:end])
                offset = end
            assert offset == len(before)
            stress = cache.sequence(after, "interleaved")
            assert cache.interleaved(after) == tuple(cache.misses(stress, size) for size in cache.CAPACITIES)


def test_original_schedules_holdout_and_new_synthetic_failures_are_kept():
    """Recompute every model comparison, including the schedule that vetoed it."""
    result = check.audit()
    report = check.brief(result)
    assert (report["archive_maps"], report["synthetic_maps"]) == (465, 144)
    assert report["archive_regressions"] == {"adjacent": 51, "trained": 14}
    assert report["synthetic_regressions"] == {"adjacent": 54, "trained": 48}
    assert report["rule"] == {"pivot": None, "separate": True}
    assert report["outcome"] == "review_issue_order" and not report["adopt"] and not report["g2"]
    assert not result["evaluation"]["model_advantage_established"]
    for name in ("baseline", "search"):
        for entry in result[name]["images"].values():
            assert entry["spills"] == 0 and entry["registers"] == 48
    with pytest.raises(ValueError, match="receipt"):
        check.image(b"tamper", b"untrusted log", result["search"]["receipt"]["arms"]["trained"])
    with pytest.raises(ValueError, match="anchor"):
        emit.change("no upstream anchor", cache.Rule(None, True))
