"""Decision loss, budget parity, counterfactual stability and device boundary."""

from fractions import Fraction as F

import pytest

from ironmule import decision_stability as audit
from ironmule import decision_training as train
from lab.portable_gpu import dream_regret102_memory as memory

review = memory.review
build = memory.build


def row(key, group, *values):
    return key, group, len(values), tuple(map(F, values))


def test_opposite_objectives_on_unseen_panels():
    panels = tuple(
        (row(name + "0", name, "3/5", "2/5"), row(name + "1", name, "1/2", "1/2"))
        for name in "AB"
    )
    seen = []

    def rank(training, context):
        seen.append([r[1] for r in training])
        assert context == 2
        return F(1), F(0)

    ans = train.select(
        panels, {"rank": rank, "fit": lambda *_: (F(49, 100), F(51, 100))}
    )
    assert seen == [["B", "B"]] * 2 + [["A", "A"]] * 2
    assert ans["selected"] == {"error": "fit", "regret": "rank"}
    assert ans["scores"]["fit"] == {"error": "3/50", "regret": "1/10"}
    assert ans["observations"] == 8 and not ans["adopt"] and not ans["rank_change"]


def test_repeated_disagreement_cannot_outvote_independent_groups():
    one = (row("x", "g", 0, 1), row("y", "g", 0, 1), row("z", "h", 1, 0))
    two = (row("v", "i", 1, 0), row("w", "j", 0, 1))
    result = train.select(
        (one, two),
        {"first": lambda *_: (F(1), F(0)), "second": lambda *_: (F(0), F(1))},
    )
    assert result["selected"] == {"regret": "first", "error": "first"}
    assert audit.fixed_action(one) == 0
    assert result["scores"]["second"]["regret"] == "1/2"


@pytest.mark.parametrize(
    "defect",
    [
        row("k", "other", 1, 0),
        row("new", "a", 0, 1),
        row("v", "new", 0, 0, 1),
        row("u", "new", -1, 2),
        ("v", "c", 2, (0.5, 0.5)),
        ("w", "c", 2, (True, False)),
    ],
)
def test_overlap_arity_leak_and_inexact_reward_rejected(defect):
    with pytest.raises(ValueError):
        train.select(((row("k", "a", 1, 0),), (defect,)), {"a": None, "b": None})


def test_perfect_but_constant_rule_has_no_learning_advantage():
    old = (row("0", "a", 1, 0), row("1", "b", 1, 0))
    held = (row("2", "c", 1, 0), row("3", "d", 1, 1), row("4", "d", 1, 0))
    result = audit.diagnose(old, held, [0] * 3, [1, 1, 0])
    assert result["control"]["leave_out"] == ["0", "1"]
    assert result["tied"] == 1 and result["constant_equivalent"]
    assert result["constant"]["gain"] == "0"
    assert (
        result["control"]["positive"] == 1
        and not result["control"]["survives_every_omission"]
    )
    assert result["next"] == "require_context_switch_against_frozen_action"
    assert not result["adopt"] and not result["rank_change"]


def test_context_switch_requires_another_panel_even_if_robust():
    old = (row("0", "a", 1, 0), row("1", "b", 1, 0))
    held = (row("2", "c", 0, 1), row("3", "d", 0, 1), row("4", "e", 1, 0))
    r = audit.diagnose(old, held, [1, 1, 0], [0] * 3)
    assert r["constant"]["survives_every_omission"] and not r["constant_equivalent"]
    assert r["next"] == "require_external_replication" and not r["adopt"]
    for a in ([1, 1], [1, -1, 0], [True, 1, 0], [1, 2, 0]):
        with pytest.raises(ValueError):
            audit.diagnose(old, held, a, [0] * 3)
    with pytest.raises(ValueError):
        audit.diagnose(old, held[:2] + old[:1], [1, 1, 0], [0] * 3)


def test_online_actions_never_observe_an_unqueried_reward():
    fit = {"selected": {"regret": "x", "error": "y"}, "forecasts": {}}
    rows = [row(str(i), str(min(i, 7)), 0, 0, 0) for i in range(10)]
    first = review.score(rows, fit, "ucb")
    assert first["picks"] == [[i % 3] for i in range(10)]
    # Set every unqueried alternative to a win. Choices must stay identical.
    altered = [
        row(r[0], r[1], *(int(k != a[0]) for k in range(3)))
        for r, a in zip(rows, first["picks"], strict=True)
    ]
    second = review.score(altered, fit, "ucb")
    assert second["picks"] == first["picks"] and second["hits"] == "0"
    reference = review.score(altered, fit, "uniform")
    assert reference["pair_gap"] == "1/3" and reference["hits"] == "20/3"
    assert first["hits"] == "10"
    with pytest.raises(ValueError):
        review.score(altered, fit, "oracle")


def test_no_gpu_rights_from_synthetic_arithmetic_or_another_source(tmp_path):
    with pytest.raises(ValueError):
        build._metadata(build.WORKER.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        build.verify({**build._metadata(build.WORKER.read_bytes()), "device": True})
    for packet in (bytes(build.PACKET_SIZE), bytes(build.PACKET_SIZE - 1)):
        with pytest.raises(ValueError):
            review.host_bytes(packet)
        with pytest.raises(ValueError, match="fixture"):
            build.build(tmp_path, tmp_path / "unavailable", {}, packet)
    assert not any(tmp_path.iterdir())
