"""Separate structural evidence, controls, aliases and work estimates."""

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_period703_panel as panel


def fixtures():
    return {
        k: dict(
            code=panel.ORIGINAL if k < "2" else sha(k.encode()),
            stream=panel.STREAM if k < "2" else sha(k.encode()),
            probe_only=True,
            reasons=[],
            registers=118,
            bytes=44160,
            delta=dict.fromkeys(panel.flow.MODES, 0),
            weighted=[0, 0, 0],
            **panel.flow.STATUS,
        )
        for k in panel.KEYS
    }


def test_neutral_control_mismatch_or_inconsistent_pressure_prevents_continuation():
    for k in ("0", "1"):
        rows = fixtures()
        rows[k]["stream"] = "f" * 64
        r = panel.decide(rows, panel.KEYS)
        assert r["veto"] == "control_mismatch" and not r["representatives"]
        assert not r["hardware_maximum"] and r["performance"] is None
    for field, value in (
        ("registers", 119),
        ("bytes", 44176),
        ("weighted", [0, 0, 1]),
        ("eligible", True),
        ("reasons", ["pressure"]),
    ):
        rows = fixtures()
        rows["5"][field] = value
        with pytest.raises(ValueError):
            panel.decide(rows, panel.KEYS)


def test_same_image_cannot_claim_two_incompatible_weight_orders():
    r = fixtures()
    r["5"] = r["3"].copy()
    r["7"] = r["4"].copy()
    r["6"] = r["0"].copy()
    out = panel.decide(r, panel.KEYS)
    assert out["controls"] == [True, True]
    assert out["ambiguous"] == ["4", "6", "7"]
    assert out["representatives"] == ["2", "3"]
    assert not out["grant"] and not out["eligible"]
    assert len(out["matches"]) == 10
    for k in panel.KEYS[2:]:
        r[k].update(reasons=["unpriced"], probe_only=False, delta=None, weighted=None)
    out = panel.decide(r, panel.KEYS)
    assert out["next"] == "stop" and out["reasons"] == {"unpriced": 6}
    with pytest.raises(ValueError):
        panel.decide(r, panel.KEYS[::-1])
