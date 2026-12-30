"""Detect loss of any required bit across the whole row image."""

from itertools import product

import pytest

from lab.portable_gpu import dream_tensor631_cuda as study


def test_minimum_sets_and_reject_all_other_covers():
    for step in (1, 2, 3):
        live = study.image(step)
        valid = [
            mask for mask in range(128) if all((row & mask) == row for row in live)
        ]
        short = min(map(int.bit_count, valid))
        assert [m for m in valid if m.bit_count() == short] == [study.infer(step)]
        for mask in range(128):
            if mask == study.infer(step):
                assert study.prove(step, mask) == 256
            else:
                with pytest.raises(ValueError):
                    study.prove(step, mask)


def test_seven_treatments_and_a_separate_fragment_ablation():
    goals = set(product((False, True), repeat=3))
    for a in study.arms():
        goals.remove(tuple(i in a.rows() for i in (1, 2, 3)))
        edits = list(study.edits(a))
        if not a.index:
            assert edits == [(study.keep.BASE, study.keep.MASK, 2)]
        else:
            assert len(edits) == len(a.rows())
            assert all(
                x.split(",(")[0].startswith("x,x_gate,offset_x+") and "odd554" in y
                for x, y, _ in edits
            )
        assert not study.proof(a)["service"]
    assert not goals
    for step in (-1, 0, True, 4):
        with pytest.raises(ValueError):
            study.image(step)
