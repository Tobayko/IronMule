"""Small exact oracles for the clock and fused source-work diagnostics."""

from collections import defaultdict
from itertools import product

import pytest

from lab.portable_gpu import dream_clock157 as clock
from lab.portable_gpu import dream_mapper159 as native
from lab.portable_gpu import dream_payload160 as payload
from lab.portable_gpu import dream_tilings158 as routes


def test_overlaps_and_touching_edges_are_never_charged_twice():
    events = [[2, 6, 0], [2, 1, 1], [4, 2, 2], [5, 4, 0], [9, 1, 0], [14, 2, 1]]
    assert clock.partition({"span_ns": 19, "events": events}) == (2, [4], 10, 3)
    for bad in (
        [],
        events[::-1],
        [[0, 0, 1]],
        [[True, 3, 1]],
        [[19, 1, 1]],
        [[-1, 2, 1]],
    ):
        with pytest.raises(ValueError):
            clock.partition({"span_ns": 19, "events": bad})


def test_shift_enclosure_uses_all_markers_and_preserves_every_internal_gap():
    windows = [(9, 3), (4, 5), (5, 2)]
    a, b = clock.enclosure(windows)
    possible = [
        d for d in range(-10, 11) if all(l + d >= 0 and r - d >= 0 for l, r in windows)
    ]
    assert list(range(a, b + 1)) == possible == list(range(-4, 3))
    for delta in possible:
        for left, right in windows:
            start = left + delta
            batch = {
                "span_ns": left + right + 11,
                "events": [[start, 3, 0], [start + 9, 2, 1]],
            }
            assert clock.partition(batch) == (start, [6], 5, right - delta)
    with pytest.raises(ValueError):
        clock.enclosure([(3, -1)])


def test_partial_edge_changes_the_adversarial_leader_margin():
    matrix = {"q4": 40, "q5": 5, "q8_with_fixup": 32}
    r = {
        "matrix": matrix,
        "kernels": 3,
        "events": dict.fromkeys(matrix, 1),
        "left": 9,
        "left_range": [6, 10],
        "right": 1,
        "right_range": [0, 4],
        "holes": [1, 2],
        "occupied": 77,
        "span": 90,
    }
    proof = clock.gap.sensitivity(matrix, [1, 2, 9, 1])
    out = clock.summarize([r], proof)
    rival = "q8_with_fixup"
    assert out["including_one_edge"]["left"][rival]["worst_lead_ns"] == -4
    assert out["including_one_edge"]["right"][rival]["worst_lead_ns"] == 4
    assert out["ideal_rounding"][rival] == {
        "half_ns_units": 6,
        "lower_margin_half_ns": 4,
    }
    with pytest.raises(ValueError):
        clock.summarize([r], clock.gap.sensitivity(matrix, [3, 10]))


def oracle(counts, j):
    # Every global multiple of j names a routed expert. Each other
    # nonempty group of that expert contributes the one private tail.
    stream = [e for e, c in enumerate(counts) for _ in range(c)]
    seams = stream[::j]
    tails = [
        e if len(range(0, c, j)) > seams.count(e) else None
        for e, c in enumerate(counts)
    ]
    return tuple(seams + tails)


@pytest.mark.parametrize("n,k,j", [(4, 2, 4), (5, 2, 4), (6, 3, 6), (7, 1, 2)])
def test_every_feasible_histogram_has_the_correct_fibre_and_endpoints(n, k, j):
    groups = defaultdict(list)
    for counts in product(range(n + 1), repeat=4):
        if sum(counts) != k * n:
            continue
        labels = oracle(counts, j)
        assert tuple(routes.map_counts(counts, j)) == labels
        groups[labels].append(sum(len(range(0, c, j // 2)) for c in counts))
    assert len(groups) > 1
    for labels, costs in groups.items():
        rec, low, high = routes.inverse(list(labels), n=n, used=k, experts=4, tile=j)
        assert rec["histograms"] == len(costs)
        assert (rec["lower"], rec["upper"]) == (min(costs), max(costs))
        for witness, cost in [(low, min(costs)), (high, max(costs))]:
            assert sum(witness) == n * k and 0 <= min(witness) <= max(witness) <= n
            assert oracle(witness, j) == labels
            assert sum(len(range(0, c, j // 2)) for c in witness) == cost


def test_discard_impossible_labels_instead_of_guessing_counts():
    for labels in (
        [0, 0, None, None],
        [1, 0, None, None],
        [0, 1, 0, None],
        [0, 1, False, None],
        [True, 1, None, None],
    ):
        with pytest.raises(ValueError):
            routes.inverse(labels, n=4, used=2, experts=2, tile=4)


def test_compact_statistic_covers_empty_experts_and_both_tile_edges():
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 39, 40]
    counts = counts + [(-sum(counts)) % 8] + [0] * 239
    a, short = payload.compact(counts)
    assert a == sum(len(range(0, x, 16)) for x in counts)
    assert 2 * a - short == sum(len(range(0, x, 8)) for x in counts)
    for bad in ([8] + [0] * 255, [1] * 255, [1] * 255 + [False], [0] * 256):
        with pytest.raises(ValueError):
            payload.compact(bad)


def test_source_word_crossover_is_independent_of_column_savings():
    per = payload.census()
    assert per == 4096
    base = payload.payload(16, 100, per)
    assert (
        payload.payload(8, 109, per)
        < base
        == payload.payload(8, 110, per)
        < payload.payload(8, 111, per)
    )
    assert routes.loads(8, 111)["columns"] < routes.loads(16, 100)["columns"]
    assert routes.loads(8, 111)["y_words"] < routes.loads(16, 100)["y_words"]


def test_foreign_routes_compiler_input_and_cpu_excerpt_cannot_mix():
    for call in (
        lambda: list(routes.layers(b"{}")),
        lambda: routes.cpu(b"{}"),
        lambda: routes.observed(b"{}", b"{}"),
        lambda: native.extract(b""),
        lambda: native.expected(bytes(702 * 512), b""),
        lambda: clock.audit(b"", b"", {"profile": ""}, {}),
    ):
        with pytest.raises(ValueError):
            call()
