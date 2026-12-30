"""Replay every failed extraction and reject damaged or duplicate evidence."""

import json

import pytest

from lab.portable_gpu import dream_scale_feedback as learn


def test_identical_recompile_cannot_supply_positive_or_independent_labels():
    raw = learn.DATA.read_bytes()
    result = learn.learn(raw)
    assert not result["eligible"] and result["new_training_examples"] == 0
    assert {m: v["mask"] for m, v in result["masks"].items()} == {
        "pair": 5,
        "single": 2,
        "fold": 1,
    }
    assert all(sum(x.values()) == 11 for x in result["matched"].values())
    assert all("pressure" in result["refusals"][k] for k in "1234567")
    assert "unknown_path" in result["refusals"]["7"]
    assert (result["masks"]["pair"]["early"], result["masks"]["pair"]["late"]) == (4, 0)
    with pytest.raises(ValueError):
        learn.learn(raw[:-1])


def test_different_program_cannot_borrow_a_previous_instruction_trace():
    data = json.loads(learn.DATA.read_bytes())
    item = data["panels"]["5"]
    item["words"] = data["panels"]["2"]["words"]
    with pytest.raises(ValueError, match="instruction stream changed"):
        learn.disassembly(item, data["control"])
