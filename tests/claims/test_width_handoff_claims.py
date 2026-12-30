"""Recompute the public A6000 comparisons. Require local parentage and two controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from measurement_archive import study_history

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("name", "pin", "host", "statuses"), [
    ("width", "e98d898d9f2a3bea579725f116d05b2b852206ff5a70fa9aa23f0c5e5f8c7084",
     "AMD EPYC 7543", ["passed", "veto", "veto", "veto"]),
    ("handoff", "98af3441aabf611b28e8e2095de0271b8eb1ab9fe33dcd4bf6062582c6f3d90f",
     "Intel Xeon E5-2683 v4", ["veto"]),
])
def test_local_controls_preserved(name, pin, host, statuses):
    raw = (ROOT / f"lab/portable_gpu/results/rtx-a6000-{name}-20261221.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pin
    report = json.loads(raw)
    readme = study_history(ROOT)
    label = "Load-dependent CUDA reduction on A6000" if name == "width" else "A6000 requalification"
    heading = f"#### 21 December 2026 · {label} with {host}\n"
    assert readme.count(heading) == 1
    block = readme.split(heading)[1].split("\n#### ")[0]
    assert "vLLM" in block
    assert report["serving_authorized"] is False
    assert [t["status"] for t in report["trials"]] == statuses
    assert report["correct"] == 636 * len(statuses)
    assert report["promotions"] == statuses.count("passed")
    for t, trial in enumerate(report["trials"]):
        assert trial["correct"] == 636 and trial["quality_correct"] == 108 and trial["matched"]
        assert bool(trial["veto_reasons"]) == (trial["status"] == "veto")
        assert trial["controls"] == ("G1" if t else "origin")
        for arm, order in zip(trial["orders"], (["A", "B", "AA"], ["B", "A", "AA"]), strict=True):
            assert arm["order"] == order
            calls = arm["exact_eight_calls"]
            if t:
                assert calls["copy_eight_calls"] > 0 and calls["quality_calls"] == 0
            else:
                assert calls is None
            for panel, metrics in arm["panels"].items():
                for label, (a, b, aa, gain) in metrics.items():
                    higher = label == "output_tps"
                    control = (max if higher else min)(a, aa)
                    expected = (1 if higher else -1) * (b / control - 1) * 100
                    assert expected == pytest.approx(gain, abs=1e-5)
                    if not t and panel in ("quality", "aggregate") and higher:
                        text = f"{control:.2f} → {b:.2f} ({gain:+.2f}%)".replace("-", "−")
                        assert text in block
                    if not t and panel == "quality" and label == "ttft_p95_ms":
                        assert f"{control:.2f} → {b:.2f} ms" in block
    for row in report["standalone_eight_row_us"]:
        times = row["median_us"]
        ratio = 1 - times["B"] / min(times["A"], times["AA"])
        assert row["rows"] == 8 and f"{100 * ratio:.2f}%" in block
    if name == "handoff":
        assert report["outcome"] == "g1_veto" and report["g2_verified"] is False
        assert report["trials"][0]["handoff"]["http_activations"] == []
