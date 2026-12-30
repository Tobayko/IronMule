"""Role checks and matched counts should not silently turn into service evidence."""

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_cold_lesson as lesson
from lab.portable_gpu import dream_cold_work as work


def test_relabeling_exposes_a_stock_winner_too():
    raw = lesson.study.read("run")
    fixed = {
        "schedule": [[cell, order, None] for cell, order in lesson.plan.schedule()],
        "deadline_ns": 60_000_000_000,
    }
    factual, roles = lesson.counterfactual(raw, fixed)
    assert factual["clear"] == 1 and not factual["all_clear"]
    assert {k: len(r["clear"]) for k, r in roles.items()} == {"A": 1, "C": 1, "X": 1}
    assert roles["C"]["positions"] == [1]
    assert roles["A"]["positions"] == roles["X"]["positions"] == [0, 2]


def test_two_distinct_singles_no_replacement():
    r = work.compare([8, 10, 12], [13, 15])
    assert r["opposite_signs"] and r["distinct_single_sums_ns"] == [18, 20, 22]
    assert r["extra_vs_one_ns"] == [1, 7] and r["savings_vs_two_ns"] == [3, 9]
    assert r["savings_fraction"] == pytest.approx([1 - 15 / 18, 1 - 13 / 22])


@pytest.mark.parametrize(
    "a,b", [([1], [2]), ([1, 2], []), ([1, True], [3]), ([1, 2], [0])]
)
def test_no_fabricated_measurement(a, b):
    with pytest.raises(ValueError):
        work.compare(a, b)


@pytest.mark.parametrize("pairs", [[10], [18], [19], [8]])
def test_neither_ties_nor_reversals_count_as_a_strict_conflict(pairs):
    assert not work.compare([8, 10], pairs)["opposite_signs"]


def test_unlinked_evidence_cannot_advance(tmp_path):
    db = Memory(tmp_path / "experience")
    db.append("cold.device", {}, {})
    db.append("cold.lesson", {}, {})
    with pytest.raises(ValueError, match="linked lesson"):
        work.remember(tmp_path)
    assert db.verify()["entries"] == 2
