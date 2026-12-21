"""The CUDA synthesis lab has separate kernel evidence and no promotion authority."""
import copy
from pathlib import Path

import pytest

from ironmule import reduction_synthesis as synth
from lab.portable_gpu import synthesis_lab as lab


def evidence():
    expected = {"matched": 816, "rejected_batches": 288}
    return {"oracle": {"control": expected.copy(), "candidate": expected.copy()},
            "periods": [[{"rows": width, "arms": [{"name": arm, "microseconds": [time] * lab.REPEATS}
                        for arm, time in zip(order, values, strict=True)]} for width in synth.WIDTHS]
                        for order, values in zip(lab.ORDERS, ((10., 8., 9.), (11., 12., 10.)), strict=True)]}


def test_workspace_is_bounded_even_when_consecutive_calls_need_more_parts():
    program = [[2, 128, 4, 8], [16, 512, 128, 4]]
    body = lab._unit(synth.source(program))
    assert body.count(b"size_t(rows)*128*sizeof(im_key)") == 1
    assert b"size_t(rows)*im_parts" not in body
    assert b"rows > 16" in body


def test_each_order_compares_to_its_faster_control_without_serving_authority():
    result = lab.summarize(evidence())
    assert result["serving_authorized"] is False
    for period, expected in zip(result["comparisons"], (1 / 9, -.1), strict=True):
        assert len(period) == 5
        assert all(row["relative_gain"] == pytest.approx(expected) for row in period)


@pytest.mark.parametrize("damage", ["oracle", "period", "order", "width", "sample", "nan", "bool"])
def test_incomplete_or_corrupt_comparison_is_rejected(damage):
    data = evidence()
    final = data["periods"][1][-1]
    if damage == "oracle":
        data["oracle"]["candidate"]["rejected_batches"] -= 1
    elif damage == "period":
        data["periods"].pop()
    elif damage == "order":
        final["arms"].reverse()
    elif damage == "width":
        final["rows"] = 8
    elif damage == "sample":
        final["arms"][2]["microseconds"].pop()
    elif damage == "nan":
        final["arms"][0]["microseconds"][7] = float("nan")
    else:
        final["arms"][0]["microseconds"][12] = True
    with pytest.raises(ValueError):
        lab.summarize(data)


def test_portable_report_reproduces_the_compiler_and_rejects_replaced_source(tmp_path, monkeypatch):
    proposal = {"parent": "7" * 64}
    sources = {"control": b"control", "candidate": b"generated"}
    monkeypatch.setattr(lab, "propose", lambda _: (copy.deepcopy(proposal), sources))
    root = tmp_path / "report"
    metrics = {**evidence(), "hardware": {"gpu": "test"}}
    payload = {"proposal": proposal, "measurements": metrics}

    def simulate(command, *, cwd, env, timeout, check, stdout):
        assert "--child" in command and check and Path(cwd).is_dir() and timeout > 0
        assert "RUNPOD_API_KEY" not in env
        return lab.subprocess.CompletedProcess(command, 0, stdout=lab.encode(payload))

    monkeypatch.setattr(lab.subprocess, "run", simulate)
    assert lab.run(tmp_path, root)["serving_authorized"] is False
    (root / "candidate.cu").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="altered synthesized CUDA"):
        lab.replay(tmp_path, root)
