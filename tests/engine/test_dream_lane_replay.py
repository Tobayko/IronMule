"""Distinguish a source and target bound compiler refusal from a speed sample."""

import json

import pytest

from lab.portable_gpu import dream_lane_replay as panel


def test_all_arms_and_denied_leg():
    raw = panel.DATA.read_bytes()
    result = panel.replay(raw)
    assert result["blocked"] == 7 and result["device_time_ns"] is None
    assert not result["hardware_limit"] and not result["grant"]
    assert [r["saved_sectors_model"] for r in result["panel"]] == [[0, 0]] * 2 + [
        [640 * 4096, 14549 * 4096]
    ] * 4 + [[409 * 4096, 9399 * 4096]] * 2
    assert [r["extra_registers"] for r in result["panel"]] == [0, 2, 2, 3, 2, 2, 0, 0]
    assert [r["extra_bytes"] for r in result["panel"]] == [
        0,
        768,
        1408,
        1280,
        1408,
        1280,
        512,
        384,
    ]
    with pytest.raises(ValueError):
        panel.replay(raw + b" ")
    data = json.loads(raw)
    data["images"][5]["vetoes"].remove("text")
    with pytest.raises(ValueError, match="veto"):
        panel.recount(data)


def test_refusals_do_not_transfer_across_builds_or_to_control():
    raw = panel.DATA.read_bytes()
    doc = json.loads(raw)
    for row in doc["images"]:
        context = {key: doc[key] for key in ("toolchain", "arch")}
        context.update({key: row["prediction"][key] for key in ("parent", "source")})
        result = panel.vetoed(raw, **context)
        if i := row["design"]["index"]:
            assert result["trial"] == i and "text" in result["vetoes"]
            assert result["permission"] is False
        else:
            assert result is None
        for key in context:
            assert panel.vetoed(raw, **(context | {key: "other"})) is None
