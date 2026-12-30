"""Mechanism checks for offline experiments. Never load an inference model."""

from collections import Counter
from itertools import combinations
from random import Random

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_marginal203 as fixture
from lab.portable_gpu import dream_repair203 as patch
from lab.portable_gpu import dream_support201 as source
from lab.portable_gpu import dream_support202 as slot
from lab.portable_gpu import dream_support203 as scope

cross = scope.cross


def layer(n, shift):
    data = bytes((17 * i + v + shift) % 256 for i in range(n) for v in range(8))
    import numpy as np

    raw = np.frombuffer(data, "u1").astype("<i4").tobytes()
    labels = dict.fromkeys(source.audit.prev.prev.trace.old.CHECKS, sha(b"stage"))
    labels["topk"] = sha(raw)
    return {
        "ids": data.hex(),
        "stage": labels,
        "tiled": sha(b"tile"),
        "split": sha(b"dispatch"),
    }


def test_rank_order_uses_physical_slots_and_rejects_last_pruned_block():
    streams = [
        {
            "calls": [
                {
                    "slot": 1 - i,
                    "span": [0, 55],
                    "selected": [54, 109],
                    "trace": {"layers": [layer(55, i + 3 * j) for j in range(3)]},
                }
            ]
        }
        for i in range(2)
    ]
    ids = source.ranks(streams, 55, 1)
    assert ids == bytes.fromhex(layer(55, 4)["ids"] + layer(55, 3)["ids"])
    with pytest.raises(ValueError, match="complete joint"):
        source.ranks(streams, 55, 3)
    streams[0]["calls"][0]["trace"]["layers"][1]["ids"] = layer(55, 1)["ids"]
    with pytest.raises(ValueError, match="altered routing"):
        source.ranks(streams, 55, 1)


@pytest.mark.parametrize(("n", "j"), [(52, 8), (110, 8), (298, 16)])
def test_rotation_preserves_only_the_correct_destinations(n, j):
    picks = cross.quartet(n, j, "rows")[0]
    moved = picks[n * 4 :] + picks[: n * 4]
    check = slot.validate_swap(picks, moved, n, j)
    assert check["valid"] and check["stale_wrong"] > 0
    wrong = bytes([moved[1], moved[0]]) + moved[2:]
    check = slot.validate_swap(picks, wrong, n, j)
    assert check["same_table"] and not check["valid"] and check["changed"] == 2
    # Relabel every occupied ID monotonically. A stable destination is
    # insufficient evidence even when its complete permutation is identical.
    foreign = bytes(i + 1 for i in moved)
    result = slot.validate_swap(picks, foreign, n, j)
    assert result["rotation"] and not result["valid"]


def test_all_eligible_single_moves_compared_with_exhaustive_stable_sort():
    rng = Random(311)
    found = 0
    for _ in range(25):
        n = 6
        picks = bytes(e for _ in range(n) for e in rng.sample(range(0, 64, 2), 8))
        order = sorted(range(len(picks)), key=picks.__getitem__)
        answers = set()
        ids = set(picks)
        for pos, src in enumerate(picks):
            for dst in ids:
                if dst in picks[pos // 8 * 8 : pos // 8 * 8 + 8]:
                    continue
                new = picks[:pos] + bytes([dst]) + picks[pos + 1 :]
                if (
                    set(new) == ids
                    and sorted(range(len(new)), key=new.__getitem__) == order
                ):
                    answers.add((pos, src, dst))
        got = list(scope.boundaries(picks, 8))
        assert answers == {tuple(m[:3]) for m in got}
        found += len(answers)
    assert found > 0


@pytest.mark.parametrize("j", [8, 16])
def test_directional_neighbor_costs_match_full_rebuild(j):
    n = 2 * (2 * j - 3)
    picks = cross.quartet(n, j, "base")[0]

    def metrics(p):
        c = Counter(p).values()
        return (
            sum(x * (x - 1) // 2 for x in c),
            sum((x + j - 1) // j for x in c),
            sum(x // j for x in c),
        )

    before = metrics(picks)
    for m in scope.boundaries(picks, j):
        after = metrics(scope.apply(picks, [m]))
        assert tuple(a - b for a, b in zip(after, before, strict=True)) == m[3:]
    assert scope.survey(picks, n, j)["joint"]["right_neighbor"] > 0


def test_histogram_can_exclude_any_extra_tile():
    ranks = bytes(range(208))
    result = fixture.construct(ranks, 26, 8)
    assert result["status"] == "peak_at_most_tile" and result["attempts"] == 0


def test_degree_preserving_repair_on_arbitrary_rank_order():
    n, j = 110, 8
    original = cross.quartet(n, j, "names")[0]
    rows = list(zip(*[iter(original)] * 8, strict=True))
    Random(23).shuffle(rows)
    original = bytes(e for r in rows for e in r)
    recipe, _ = fixture.plan(Counter(original), n, j)
    corrected, info = patch.repair(original, n, j, recipe)
    outcome = fixture.verify(corrected, original, n, j)
    assert Counter(Counter(original).values()) == Counter(
        Counter(corrected[0]).values()
    )
    assert info["swaps"] <= info["assigned"] - info["matched"]
    assert outcome["cells"][3]["pairs"] == outcome["cells"][0]["pairs"] + 16
    with pytest.raises(ValueError):
        fixture.verify(corrected[:-1] + (corrected[0],), original, n, j)


def test_alignment_is_optimal_only_for_the_fixed_label_order():
    random = Random(61)
    for length in range(1, 8):
        rows = [random.sample(range(12), 8) for _ in range(length)]
        for k in range(length + 1):
            required = random.choices(range(12), k=k)
            expected = max(
                sum(e in rows[i] for i, e in zip(indices, required, strict=True))
                for indices in combinations(range(length), k)
            )
            assignment, score = patch.align(rows, required)
            assert score == expected and assignment == sorted(assignment)
            assert [v for _, v in assignment] == required


def test_exchanges_fail_closed_without_complete_target():
    rows = [list(range(8)), list(range(8, 16))]
    with pytest.raises(ValueError, match="invalid assignment"):
        patch.install(rows, [(0, 1), (0, 9)])
    with pytest.raises(ValueError, match="multiplicity"):
        patch.install(rows, [(1, 19)])
