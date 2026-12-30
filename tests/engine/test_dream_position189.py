"""Defend blocked attribution, partial routing information and the observation budget."""

from collections import defaultdict
from fractions import Fraction
from itertools import permutations, product

import pytest

from lab.portable_gpu import dream_invariant191 as inv
from lab.portable_gpu import dream_matched190 as matched
from lab.portable_gpu import dream_pairs190 as bounds
from lab.portable_gpu import dream_position189 as profile
from lab.portable_gpu import dream_priority191 as policy


def test_last_dense_suffix_is_not_a_fortieth_expert():
    starts = list(range(4, 4 + 39 * 13, 13))
    pre = [i - 4 for i in starts] + [39 * 13]
    post = [i + 6 for i in starts]
    profile.align(starts, pre, post, 39 * 13 + 3)
    with pytest.raises(ValueError, match="incomplete"):
        profile.align(starts, pre[:-1], post, 39 * 13 + 3)
    post[-1] += 2
    with pytest.raises(ValueError, match="misplaced"):
        profile.align(starts, pre, post, 39 * 13 + 3)


@pytest.mark.parametrize("width", [26, 110, 298])
def test_control_triples_are_unique_given_padding(width):
    tags = profile.geometry(width)
    for pad, count in ((1, 39), (8, 40)):
        assert [v for k, v in tags.items() if k.endswith("/" + str(pad))] == [count]
    assert sum(tags.values()) == 307


def test_later_means_do_not_overweight_a_phase_with_nine_repeats():
    values = ([1, 1, 1, 1000] * 10)[:39]
    a = matched.matched(values)
    assert a["ratio_ppm"] == 1000000
    assert a["late_x72"] == [72, 72, 72, 72000]
    with pytest.raises(ValueError, match="series"):
        matched.matched(values[:-1])


def test_common_factor_and_last_phase_reversal():
    early = lambda a: matched.matched([*a] + [10] * 35)
    x = early([21, 21, 21, 19])
    y = early([20] * 4)
    assert matched.compare(x, y) == (True, False)
    assert matched.compare(early([20] * 4), y) == (False, False)
    # Rounded ppm can be equal while the exact comparisons differ.
    x = matched.matched([10**9 + 1] * 4 + [10**9] * 35)
    y = matched.matched([10**9] * 39)
    assert x["ratio_ppm"] == y["ratio_ppm"]
    assert matched.compare(x, y) == (True, True)


def test_matrix_and_full_triples_can_disagree():
    roles = {k: [[10, 10, 10] for _ in range(39)] for k in profile.ROLES}
    for k in ("q4", "q5"):
        for i in range(4):
            roles[k][i] = [1, 1, 20]
    assert matched.phase_view(roles, whole=False)["above_every_phase"]
    assert not matched.phase_view(roles, whole=True)["above_both"]


def test_first_expert_is_not_padding_and_bool_is_not_an_id():
    cols = [0] * 149 + [0] + [None] * 255
    assert matched.occupied(cols) == (150, 1)
    cols[149] = False
    with pytest.raises(ValueError, match="labels"):
        matched.occupied(cols)


@pytest.mark.parametrize(
    ("n", "used", "e", "w"), [(3, 2, 4, 2), (4, 2, 5, 3), (5, 3, 5, 4)]
)
def test_extrema_count_every_small_histogram_without_inventing_a_route(n, used, e, w):
    grouped = defaultdict(list)
    for counts in product(range(n + 1), repeat=e):
        if sum(counts) == n * used:
            # Assign seams directly from expanded sorted ranks. The surplus
            # over full or partial groups containing a seam is the tail.
            expanded = [j for j, c in enumerate(counts) for _ in range(c)]
            seams = expanded[::w]
            labels = seams + [
                j if (c + w - 1) // w > seams.count(j) else None
                for j, c in enumerate(counts)
            ]
            grouped[tuple(labels)].append(sum(c * (c - 1) // 2 for c in counts))
    # At width two the 44 histograms have 37 distinct label maps,
    # but every map fixes the pair count. Widths three and four do not.
    assert (
        len(grouped),
        sum(map(len, grouped.values())),
        sum(len(set(g)) > 1 for g in grouped.values()),
    ) == {2: (37, 44, 0), 3: (130, 320, 49), 4: (180, 651, 105)}[w]
    for key, possible in grouped.items():
        ways, low, high, a, b = bounds.extrema(
            list(key), n=n, used=used, experts=e, width=w
        )
        assert (ways, low, high) == (len(possible), min(possible), max(possible))
        assert bounds.pairs(a) == low and bounds.pairs(b) == high


def test_impossible_seam_cannot_be_perpetuated_as_training_data():
    with pytest.raises(ValueError, match="impossible|incomplete"):
        bounds.extrema([0, 0, None, None], n=2, used=2, experts=2, width=2)


def test_random_expectation_accounts_for_ties_and_misses():
    values = [2, 2, 3, 7, 9, 9]
    shots = list(permutations(values, 3))

    def mean(seq):
        return Fraction(sum(seq), len(shots))

    captured, best, hits = policy.random_expected(values, 3)
    assert captured == mean(map(sum, shots))
    assert best == mean(map(max, shots))
    first = [r.index(9) + 1 if 9 in r else 0 for r in shots]
    assert hits == [Fraction(first.count(i), len(shots)) for i in range(4)]


@pytest.mark.parametrize("name", policy.METHODS[:-1])
def test_policies_receive_exactly_four_revealed_values(name):
    model = (policy.fractions(list(range(39, 0, -1))),)
    queries = []

    def lookup(i):
        assert i not in queries and len(queries) < 4
        queries.append(i)
        return 739 if i == 8 else i + 1

    assert policy.probes(name, model, lookup) == queries and len(queries) == 4


def test_invariant_order_and_unknown_responses():
    model = tuple(
        policy.fractions([a, b, 5, 4] + [1] * 35) for a, b in [(100, 20), (90, 30)]
    )
    plan = inv.compile_policy(model)
    assert plan.prefix == (0, 1, 2, 3)
    assert [r[1] for r in plan.proof] == [38, 37, 36, 35]
    for seq in product((1, 10**18), repeat=4):
        assert plan.observe(seq.__getitem__) == policy.probes(
            "adaptive", model, seq.__getitem__
        )
    with pytest.raises(ValueError, match="observation"):
        plan.observe(lambda _: 0)


def test_no_specialization_beyond_a_data_dependent_decision():
    model = (
        policy.fractions([100, 10, 8, 1] + [1] * 35),
        policy.fractions([40, 70, 1, 7] + [1] * 35),
    )
    plan = inv.compile_policy(model)
    assert plan.prefix == (0, 1)
    outputs = []
    for row in ([100, 10, 8, 1], [40, 70, 1, 7]):
        result = plan.observe(row.__getitem__)
        assert result == policy.probes("adaptive", model, row.__getitem__)
        outputs.append(result[2])
    assert outputs == [2, 3]


def test_flat_ties_do_not_create_a_strict_model_proof():
    model = (policy.fractions([1] * 39),)
    assert inv.compile_policy(model).prefix == ()
    with pytest.raises(ValueError, match="untrusted"):
        inv.compile_policy((tuple([1 / 39] * 39),))
    with pytest.raises(ValueError, match="budget"):
        policy.score([1] * 39, [1, 1, 2, 3])
