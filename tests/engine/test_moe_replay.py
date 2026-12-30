"""The advisory profiler must preserve exclusive time and hide held clocks."""
import json

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_moe_replay as replay


def test_overlapped_markers_and_out_of_sample_prediction_keep_separate_claims():
    panel = replay.replay()
    totals = panel["census"]["totals"]
    assert totals["events"] == 369399
    assert totals["union_ns"] + totals["uncovered_ns"] == totals["wall_ns"] == 4552690974
    assert totals["work_ns"] - totals["union_ns"] == 1751700
    assert sum(panel["census"]["exclusive_ns"].values()) + 944254 == totals["union_ns"]
    assert panel["pair"]["calls"] == 12
    assert panel["half_duration"]["share"] == 178307176 / 588798118
    assert panel["conditional_roofline"]["measured_dram_bytes"] is None
    assert all(r["regret_ns"]["exposure"] == 0 < r["regret_ns"]["frequency"] for r in panel["selection"].values())
    for name in ("held", "novel", "110"):
        errors = panel["timing_errors"][name]["errors_ns"]
        assert errors["tokens"]["mae"] < errors["tiles"]["mae"]
    assert panel["http_gain"] is panel["actual_critical_path"] is panel["measured_gain"] is None
    for key in ("g2", "serving_authorized", "launch_authorized", "approved", "hardware_maximum"):
        assert panel[key] is False


def test_clock_rejects_reallocation_even_if_total_work_appears_unchanged(monkeypatch):
    data = json.loads(replay.DATA.read_bytes())
    first = data["markers"][0][-1]
    first["other"][3] -= 1
    first["dense"][3] += 1
    changed = encode(data)
    monkeypatch.setattr(replay, "DIGEST", sha(changed))
    with pytest.raises(ValueError):
        replay._windows(changed)


def test_same_seed_novel_shapes_stay_hidden_and_never_augment_the_fit():
    rows, routes, _ = replay._windows(replay.DATA.read_bytes())
    markers, train, held = replay._partition(rows)
    assert len(held) == 45 and len(train) == 25
    assert all(m.key in held for m in markers if m.tokens in (55, 110) or m.seed == 44117)
    key = next(m.key for m in markers if m.seed == 44021 and m.tokens == 110)
    with pytest.raises(ValueError):
        replay._fit(markers, {**train, key: held[key]}, routes, 768_000_000_000)
