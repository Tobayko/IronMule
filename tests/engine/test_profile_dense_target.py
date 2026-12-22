"""Decode targeting is diagnosis, never serving qualification."""
from copy import deepcopy

import pytest

from lab.portable_gpu import profile_dense_target as target, profile_dream


def test_repeated_two_user_and_mixed_losses_are_not_confused_with_a_single_large_loss():
    rows = list(target._records())
    counts = target.losses(rows)
    assert (counts["2"]["trials"], counts["2"]["orders"]) == (6, 10)
    assert (counts["mixed"]["trials"], counts["mixed"]["orders"]) == (6, 8)
    assert counts["4"]["trials"] == 3 and counts["4"]["worst"] < counts["2"]["worst"] < 0
    with pytest.raises(ValueError):
        target.losses([rows[0], rows[0]])
    with pytest.raises(ValueError):
        target.losses(rows[:1])
    rows[0]["trials"][-1]["measurements"].pop()
    with pytest.raises(ValueError):
        target.losses(rows)


def test_analysis_of_past_capture_does_not_accept_a_new_digest():
    with pytest.raises(ValueError, match="archive digest"):
        profile_dream.analyze_20261221(b"new")
    with pytest.raises(ValueError, match="archive digest"):
        target.propose(b"new", b"untrusted")


def test_only_unique_dense_leader_with_complete_paired_shapes_is_eligible():
    phase = dict(batches=8, unique_leader=True, leader_ns=60, sum_ns=100,
                 leader="void mul_mat_vec_q<(ggml_type)8, 2, false, false, false>(...)",
                 leading_shapes=[dict(grid=[4096, 1, 1], block=[32, 4, 1], count=320, ns=40),
                                 dict(grid=[256, 1, 1], block=[32, 4, 1], count=320, ns=20)])
    assert target._geometry({"phases": {"decode": phase}}, 2)["grid_ns"] == 40
    with pytest.raises(ValueError):
        target._geometry({"phases": {"decode": phase}}, 4)
    for change in (dict(grid=[2048, 1, 1]), dict(block=[32, 2, 1]), dict(count=319), dict(ns=20)):
        data = deepcopy(phase)
        data["leading_shapes"][0].update(change)
        with pytest.raises(ValueError):
            target._geometry({"phases": {"decode": data}}, 2)
