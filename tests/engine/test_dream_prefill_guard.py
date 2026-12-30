"""Repetition and stability cannot stand in for a matched reference."""

import pytest

from lab.portable_gpu import dream_prefill_guard as guard


def test_references_need_both_streams_even_when_first_token_agrees():
    fixed = {
        "final_prompt": False,
        "decode_first": [False, False],
        "decode_second": [False, False],
    }
    assert not guard.discrepancy(fixed)
    assert guard.discrepancy({**fixed, "decode_second": [False, True]})
    with pytest.raises(ValueError, match="incomplete"):
        guard.discrepancy({**fixed, "decode_second": [False]})
    with pytest.raises(ValueError, match="missing"):
        guard.discrepancy({**fixed, "final_prompt": None})


def test_cannot_substitute_a_different_loss_after_learning():
    with pytest.raises(ValueError, match="detached"):
        guard.reflect({"evidence": {"report": {}}, "lesson": {"evidence": "a" * 64}})


def test_an_empty_db_cannot_invent_a_policy(tmp_path):
    with pytest.raises(ValueError, match="linked"):
        guard.remember(tmp_path)
    assert not list(guard.p.Memory(tmp_path / "experience").entries())
