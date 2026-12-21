"""Cross-check the optional read-only explanation against both raw evidence and verdict."""
import json
import sys

import pytest
from test_generation_bundle import _trial
from test_paired_watch import archive  # noqa: F401

from ironmule._experience_store import encode
from lab.portable_gpu import verify_generations as verifier


def test_explanation_requires_replay_and_leaves_result_and_authority_alone(archive, tmp_path, monkeypatch, capsys):  # noqa: F811
    _trial(tmp_path, archive)
    original = verifier.verify(tmp_path, records=True)
    monkeypatch.setattr(sys, "argv", ["verify", str(tmp_path), "--records", "--explain"])
    verifier.main()
    explained = json.loads(capsys.readouterr().out)
    detail = explained["trials"][0].pop("diagnosis")
    assert encode(explained) == encode(original) and explained["import_authorized"] is False
    assert detail["strict_gain_floors"] == {"output_tps": .01}
    assert detail["repeated_losses"] == detail["reasons"] == []
    assert len(detail["orders"]) == 2 and all(r["regressions"] == 0 for r in detail["orders"])
    for row in detail["orders"]:
        assert row["ttft_p50_ms"]["candidate"] == 42.5 and row["ttft_p50_ms"]["stronger_control"] == 50.
    path = tmp_path / "1/0-AA.json"
    changed = json.loads(path.read_bytes())
    changed["result"]["copy_waves"][0]["requests"][0]["ttft_ms"] = 1.
    path.write_bytes(encode(changed))
    with pytest.raises(ValueError):
        verifier.main()
    assert not capsys.readouterr().out


def test_repeated_loss_must_match_load_metric_and_sign(archive, tmp_path):  # noqa: F811
    _trial(tmp_path, archive)
    data = json.loads((tmp_path / "1/verdict.json").read_bytes())
    data["learning"]["minimum_gain"] = .033
    data["scope"]["strategy"] = {"triple": 0}
    left, right = data["rounds"]
    left["performance"]["4"]["ttft_p50_ms"]["relative_gain"] = -.12
    right["performance"]["8"]["ttft_p50_ms"]["relative_gain"] = -.15
    right["performance"]["4"]["ttft_p95_ms"]["relative_gain"] = -.2
    for row in (left, right):
        row["quality"]["A"]["latency_p95_ms"] = 80.
        row["quality"]["B"]["latency_p95_ms"] = 84.
    control = {"training_rows": 180}
    summary = verifier._explain(data, control)
    assert summary["strict_gain_floors"] == {"output_tps": .033, "ttft_p50_ms": .01}
    assert summary["repeated_losses"] == [{"metric": "latency_p95_ms", "load": "quality", "loss_at_least": .05}]
    right["performance"]["4"]["ttft_p50_ms"]["relative_gain"] = -.10
    assert verifier._explain(data, control)["repeated_losses"][0] == {
        "metric": "ttft_p50_ms", "load": "4", "loss_at_least": .1}
