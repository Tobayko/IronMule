"""Mirror the two orders and reject spurious gains from a wrong bound."""

import pytest

from lab.portable_gpu import dream_offset_study as study


def test_reverse_order_uses_the_second_slot_as_control_and_keeps_mixed_signs():
    a, b = study.bracket([108, 97, 103, 114, 106, 108])
    assert a["sign"] == 1 and a["margin"] == pytest.approx(6 / 103)
    assert b["sign"] == -1 and b["margin"] == pytest.approx(-8 / 106)
    pair = study.bracket([100, 99, 98, 1, 1, 1])
    out = study._stats([(a, b), pair])
    assert out["reversed"] == out["changed"] == 1
    assert out["both_higher"] == out["both_lower"] == 0
    assert all(t["ambiguous"] == 1 for t in out["orders"])
    for series in (
        [1, 2, 3, 4, 5],
        [1, 2, 3, False, 4, 5],
        [1, 2, 3, 4, 5, float("nan")],
    ):
        with pytest.raises(ValueError):
            study.bracket(series)


def test_client_with_slowest_delivery_can_change_after_an_intervention():
    # The first client improves by 40. The second now limits the wave.
    c = [{"first": 200, "own": 80}, {"first": 197, "own": 8}]
    assert study._counter(c, "first", "own", 0.5) == pytest.approx(7 / 200)


def test_reversed_inputs_use_per_slot_logits_and_tokens():
    def case(prompts):
        # Both call orders are 55,26 then 26,55 despite slot reversal.
        return {
            "inputs": [{"prompt": p} for p in prompts],
            "answer": {
                "distributions": ["Aa", "Ab", "Bb", "Ba"],
                "by_client": list(prompts),
            },
        }

    def fake(rows):
        return [
            {
                "clients": [
                    dict.fromkeys(("first", "finish", "before", "wait"), v)
                    for v in rows
                ]
            }
            for _ in range(6)
        ]

    inputs = {1: case("ab"), 2: case("ba")}
    histories = {1: fake([5, 11]), 2: fake([8, 15])}
    got = study.align(2, 1, inputs, histories)
    assert [r["medians"]["first"] for r in got] == [-3, 10]
    assert all(r["same_logits"] == [True, True] and r["answers_identical"] for r in got)
    inputs[2]["answer"]["distributions"][2] = "changed"
    got = study.align(2, 1, inputs, histories)
    assert got[0]["same_logits"] == [True, False] and all(got[1]["same_logits"])
    inputs[1]["inputs"][0]["prompt"] = "c"
    with pytest.raises(ValueError):
        study.align(2, 1, inputs, histories)
