"""Necessary savings from a single delayed call, with synthetic clock records."""

import pytest

from lab.portable_gpu.dream_pair_scope import bound


def triple(initial=10):
    def row(arm):
        early = [[100 + i, 700 + i] for i in range(initial)]
        # The second set of clocks is relative to admission.
        rest = [[180 + i, 500 + i] for i in range(16 - initial if initial else 2)]
        return {
            "arm": arm,
            "case": [10627, 55, initial],
            "inputs": "same",
            "wave_ns": 1000,
            "pair": {"ns": 100},
            "release_ns": 300 if initial else None,
            "requests": early + rest,
        }

    return [row(arm) for arm in ("A", "B", "AA")]


def test_only_speed_ties_require_an_extra_tick():
    result = bound(triple())
    assert result["optimistic_savings_needed_ns"] == {
        "A": {"pair": 1, "wave": 1},
        "AA": {"pair": 1, "wave": 1},
    }
    assert result["lower_bound_ns"] == 1
    assert not result["pair_alone_ruled_out"]


@pytest.mark.parametrize("reverse", [False, True])
def test_one_earlier_first_token_loss_is_irreparable_in_either_order(reverse):
    a, b, aa = triple()
    b["pair"]["ns"] = 99
    b["wave_ns"] = 999
    aa["requests"][4][0] -= 1
    rows = [b, a, aa] if reverse else [a, b, aa]
    result = bound(rows)
    assert result["order"] == [r["arm"] for r in rows]
    assert result["lower_bound_ns"] == 0
    assert result["preexisting_losses"] == {"A": [], "AA": [4]}
    assert result["outside_reach"] and result["pair_alone_ruled_out"]
    assert not result["wave_cost_exceeds_pair"]


def test_each_clock_keeps_its_own_origin_and_stronger_control():
    a, b, aa = triple()
    aa["release_ns"] = 310
    a["requests"][8][1] -= 42
    aa["requests"][10][0] -= 70
    aa["requests"][15][1] -= 101
    result = bound([b, a, aa])
    assert result["optimistic_savings_needed_ns"] == {
        "A": {"pair": 1, "wave": 1, "last_8": 42},
        "AA": {"pair": 1, "wave": 1, "first_10": 70, "last_15": 101},
    }
    # Even granting every later clock all the saved time is insufficient.
    assert result["lower_bound_ns"] == 101
    assert result["pair_alone_ruled_out"]
    assert not result["outside_reach"] and not result["wave_cost_exceeds_pair"]


@pytest.mark.parametrize("difference,blocked", [(99, False), (100, True)])
def test_whole_wave_must_win_strictly(difference, blocked):
    a, b, aa = triple()
    a["wave_ns"] -= difference
    result = bound([a, b, aa])
    assert result["lower_bound_ns"] == difference + 1
    assert result["wave_cost_exceeds_pair"] is blocked
    assert result["pair_alone_ruled_out"] is blocked


def test_simultaneous_pair_has_no_exempt_first_tokens():
    a, b, aa = triple(0)
    b["requests"][0][0] += 60
    b["requests"][1][1] += 90
    result = bound([a, b, aa])
    assert result["optimistic_savings_needed_ns"]["AA"] == {
        "pair": 1,
        "wave": 1,
        "first_0": 60,
        "last_1": 90,
    }
    assert result["lower_bound_ns"] == 90
    assert not result["pair_alone_ruled_out"]


@pytest.mark.parametrize(
    "path,value",
    [
        (("requests", 0, 0), 300),  # Early first token at release
        (("requests", 9, 1), 300),  # Early completion at release
        (("requests", 10, 1), 700),  # Release + completion equals wave end
        (("requests", 15, 0), 505),  # First token equals completion
        (("release_ns",), 900),  # Pair touches wave end
        (("pair", "ns"), True),
        (("inputs",), "foreign"),
        (("case", 0), 10628),
    ],
)
def test_incompatible_control_cannot_set_a_bound(path, value):
    rows = triple()
    target = rows[-1]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        bound(rows)


def test_second_control_must_close_the_comparison():
    a, b, aa = triple()
    with pytest.raises(ValueError, match="order"):
        bound([a, aa, b])
