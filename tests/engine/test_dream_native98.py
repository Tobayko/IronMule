"""Fresh prefix study. Structural and learning checks independent of a native model."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ironmule import prompt_learning as learning
from lab.portable_gpu import dream_native98_review as review

pair = review.worker.pair
plan = review.plan


def _rows(k=9):
    return [
        [i + int(i >= k and s == 1), i, s, i == 25] for s in (0, 1) for i in range(26)
    ]


def test_split_keeps_suffix_order_and_divergent_tokens_in_their_own_slots():
    for k in (1, 9, 25):
        rows = _rows(k)
        both, a = pair.parts(rows, "B")
        single, b = pair.parts(rows, "C")
        assert a == b == rows[k:26] + rows[26 + k :]
        assert both == single + [[r[0], r[1], 1, False] for r in single]
        assert single == rows[:k]
        assert [x[2] for x in b if x[3]] == [0, 1]
    for k in (0, 26):
        with pytest.raises(ValueError):
            pair.parts(_rows(k), "C")
    for col, value in ((1, 1), (2, 2), (3, True)):
        rows = _rows()
        rows[26][col] = value
        with pytest.raises(ValueError):
            pair.parts(rows, "C")


def _engine():
    pos = [-1, -1]
    copies = []

    def copy(memory, src, dst, p0, p1):
        copies.append([src, dst, p0, p1])
        pos[dst] = pos[src]

    engine = SimpleNamespace(
        gpu_layers=0,
        recurrent=True,
        pool=None,
        prefix_reuse=False,
        settings={"kv_unified": False},
        shared=False,
        speculate=False,
        _argmax_only=None,
        seqs=16,
        seq_ctx=1024,
        memory=pos,
        L=SimpleNamespace(
            llama_memory_seq_cp=copy, llama_memory_seq_pos_max=lambda mem, i: mem[i]
        ),
    )
    b = SimpleNamespace(
        token=[0] * 110,
        pos=[0] * 110,
        n_seq_id=[0] * 110,
        logits=[0] * 110,
        seq_id=[[0] for _ in range(110)],
    )
    return engine, b, copies


@pytest.mark.parametrize(
    "damage", ["busy", "unified", "device", "reuse", "not_hybrid", "selector"]
)
def test_foreign_or_live_sequence_is_rejected_before_decode_or_copy(damage):
    e, b, copies = _engine()
    if damage == "busy":
        e.memory[1] = 0
    if damage == "unified":
        e.settings["kv_unified"] = True
    if damage == "device":
        e.gpu_layers = -1
    if damage == "reuse":
        e.prefix_reuse = True
    if damage == "not_hybrid":
        e.recurrent = False
    if damage == "selector":
        e._argmax_only = object()
    with pytest.raises(ValueError):
        pair.run(e, pytest.fail, b, _rows(), "C")
    assert not copies


def test_suffix_failure_never_reenters_or_falls_back_to_stock():
    e, b, copies = _engine()
    calls = []

    def decode(batch, outputs, *, evict):
        calls.append(batch.n_tokens)
        assert not evict
        if not outputs:
            e.memory[0] = 8
            return []
        raise RuntimeError("native failure")

    with pytest.raises(RuntimeError, match="native failure"):
        pair.run(e, decode, b, _rows(), "C")
    assert copies == [[0, 1, 0, -1]]
    assert calls == [9, 34]
    with pytest.raises(ValueError, match="live sequence"):
        pair.run(e, decode, b, _rows(), "C")
    assert calls == [9, 34]


def _blocks():
    def block(p, l):
        base = dict.fromkeys(learning.ARMS, 100)
        table = {**base, "B": 125, "C": 80, "S": 80}
        return learning.PromptBlock(
            p, l, dict.fromkeys(base, 400), dict.fromkeys(base, 500), table, base
        )

    return [block(p, l) for p in (2, 3) for l in (7, 16)]


def test_diagnosis_rejects_repeated_units_ambiguous_clocks_and_partial_panels():
    rows = _blocks()
    for bad in (rows[:2], rows[:-1], rows + rows[:1], rows[:3] + [rows[1]]):
        with pytest.raises(ValueError):
            learning.diagnose(bad)
    for wrong in (True, 0, 500):
        with pytest.raises(ValueError):
            learning.diagnose(
                [replace(rows[0], short={**rows[0].short, "A": wrong}), *rows[1:]]
            )


def test_separated_prompt_savings_do_not_imply_end_to_end_credit():
    rows = _blocks()
    result = learning.diagnose(rows)
    assert result["next_questions"][0] == ["short", "check_downstream_cost"]
    assert result["contrasts"]["first"]["all"]["direction"] == "unresolved"
    assert result["panel_count"] == 2 and not result["automatic_adoption"]
    assert learning.diagnose(rows[::-1]) == result
    for value, expected in ((83, "unresolved"), (140, "reversal")):
        other = deepcopy(rows)
        other[0].short["X"] = value
        if value == 140:
            other[0].short.update(X=100, C=140)
        diagnosis = learning.diagnose(other)
        assert diagnosis["contrasts"]["short"]["all"]["direction"] == expected
        assert diagnosis["next_questions"][0][1] != "check_downstream_cost"


def _train():
    def case(panel, lead, arm):
        t = 80 if arm == ("C" if lead == 7 else "L") else 100
        return {
            "panel": panel,
            "lead": lead,
            "arm": arm,
            "wave": {"jobs": {"key": {"worker": [[t, 5]], "terminal": 2 * t}}},
        }

    return [
        [case(*spec, k) for k in order]
        for spec, order in zip(plan.TRAIN, review.fit.TRAIN, strict=True)
    ]


def test_grouped_cv_preserves_an_actual_crossover_and_refuses_held_inputs():
    train = _train()
    weights = review.fit.fit(train)
    assert weights["rule"] == [1, 1] and min(weights["cv"]) == 0
    assert [weights["policies"][l]["dream"] for l in ("7", "16")] == ["C", "L"]
    assert not any(weights[k] for k in plan.p.plan.DENY)
    held = [
        {
            "lead": l,
            "target": dict(weights["predictions"][str(l)]),
            "comparisons": {k: {"clean": False} for k in "BCLS"},
        }
        for _, l in plan.HELD
    ]
    score = review.evaluate(weights, held)
    assert score["mae"] == score["regret"]["dream"] == 0
    assert score["zero"] > 0 and score["regret"]["uniform"] > 0
    assert score["dream_clean"] == 0 and not score["beats_all"]
    train[0][1]["panel"] = 2
    with pytest.raises(ValueError):
        review.fit.fit(train)


def test_budget_charges_common_training_and_controls_with_one_blind_pick():
    def block():
        return [
            {"arm": k, "wave": {"elapsed": (20 if k == "C" else 10)}} for k in "ABCLSX"
        ]

    data = {"train": [block() for _ in range(4)], "held": [block() for _ in range(4)]}
    score = {
        "regret": {"dream": 0, "uniform": 0},
        "blocks": [{"picks": {"dream": "C"}} for _ in range(4)],
    }
    ledger = review.equal_budget(data, score)
    assert ledger["shared_ns"] == 360 and ledger["worker_ns"] == {
        "dream": 440,
        "uniform": 410,
    }
    assert ledger["picks_per_method"] == 4 and not ledger["actual_equal_runtime"]
    data["held"][0].pop()
    with pytest.raises(ValueError):
        review.equal_budget(data, score)
