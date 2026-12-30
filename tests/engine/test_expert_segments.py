"""Independent failure cases for unequal recurrent prefill evidence."""

from copy import deepcopy

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_pairs481_analysis as analysis
from lab.portable_gpu import dream_pairs481_verify as proof


def layer(n):
    return [n] * 8 + [0] * 248


def test_joined_input_cannot_hide_a_split_without_changing_the_estimate():
    # A toy 16-token joint call (one group per expert) decomposed
    # into two 8-token calls (no sharing at all).
    blocks = [[layer(8) for _ in range(3)] for _ in range(2)]
    actual = analysis._score(blocks[0] + blocks[1])
    fictitious = analysis._score(analysis._aggregate(blocks))
    assert actual["groups"] == actual["tg"] == 0 and actual["wg"] < 0
    assert fictitious["groups"] == 24 and fictitious["tg"] > 0
    assert actual["base"] > fictitious["base"]


def test_wrong_graph_with_identical_total_and_slot_count_is_rejected():
    cases = [
        {"lengths": a, "blocks": [[layer(n) for _ in range(3)] for n in g]}
        for a, g in zip(proof.LENGTHS, proof.WIDTHS, strict=True)
    ]
    assert analysis.rows_for(4) == [[26, 26], [29]]
    analysis._validate(cases)
    for wrong in ((81,), (29, 52), (53, 28)):
        damaged = deepcopy(cases)
        damaged[4]["blocks"] = [[layer(n) for _ in range(3)] for n in wrong]
        with pytest.raises(ValueError):
            analysis._validate(damaged)
    cases[4]["blocks"][1][0][0] = True
    with pytest.raises(ValueError):
        analysis._validate(cases)


def test_forward_private_capture_cannot_use_truncated_or_aliased_routes():
    part = b"".join([bytes(range(8)) * 110, bytes(8192 * 110)])
    frames = [
        [n, {"routes": sha(bytes(range(8)) * n), "values": sha(bytes(8192 * n))}]
        for blocks in proof.WIDTHS
        for n in blocks
        for _ in range(3)
    ]
    with pytest.raises(ValueError):
        proof.private(frames, sha(part), part)
    repeated = bytes(110 * 8200)
    frames[0][1]["routes"] = sha(repeated[:880])
    with pytest.raises(ValueError):
        proof.private(frames, sha(repeated), repeated)


def test_a_callback_receipt_in_a_control_is_a_failure():
    item = {
        "columns": 110,
        "layers": [
            {k: "e" * 64 for k in ("routes", "values", "gate", "up")} for _ in range(3)
        ],
    }
    assert len(list(proof._frames({"frames": [item]}, "B", 1))) == 3
    for role in ("A", "AA"):
        with pytest.raises(ValueError):
            list(proof._frames({"frames": [item]}, role, 1))
    item["columns"] = True
    with pytest.raises(ValueError):
        list(proof._frames({"frames": [item]}, "B", 1))
