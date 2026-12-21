"""Public A6000 statements must agree with the archived per-wave costs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab/portable_gpu/results"


def test_measured_shares_and_limitations():
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    readme = (ROOT / "README.md").read_text().split("Where the A6000 spends time on a prompt", 1)[1].split("####", 1)[0]
    data = json.loads((RESULTS / "rtx-a6000-cupti-20261221.json").read_bytes())
    assert data["seeds"] == [44021, 44117]
    assert data["http_comparison"] is data["serving_authorized"] is data["kernel_speedup_measured"] is False
    assert "no new HTTP speedup" in readme and "vLLM" in readme
    assert len(data["waves"]) == 12 and data["selected_width"] == 8
    kernels = answers = 0
    for case, (label, tile) in {
        "copy2": ("Two copy tasks", 16), "copy4": ("Four copy tasks", 16), "mixed16": ("Sixteen mixed", 8),
        "2+14": ("Mixed 2+14", 8), "7+9": ("Mixed 7+9", 8), "tail2": ("Last two mixed", 8),
    }.items():
        shares, compact = [], []
        for seed in data["seeds"]:
            row = data["waves"][f"{seed}-{case}"]
            answers += 2 * row["responses_per_pass"]
            assert row["outside"] == {"count": 0, "duration_ns": 0}
            for phase in row["phases"].values():
                assert sum(phase["families_ns"].values()) == phase["sum_ns"] >= phase["union_ns"] > 0
                assert sum(t["ns"] for t in phase["leading_shapes"]) == phase["leader_ns"]
                kernels += phase["kernels"]
            pre = row["phases"]["prefill"]
            assert f"mul_mat_q<(ggml_type)12, {tile}, false, (ggml_prec)30, true, false>" in pre["leader"]
            shares.append(f'{100 * pre["leader_ns"] / pre["sum_ns"]:.2f}%')
            compact.append(f'{100 * pre["compact_ns"] / pre["sum_ns"]:.3f}%')
            if case == "7+9":
                largest = pre["leading_shapes"][0]
                assert largest["grid"] == [366, 8, 1]
                assert f'{largest["ns"] / 1e6:.2f}' in doc and f'{pre["leader_ns"] / 1e6:.2f}' in doc
        assert f'| {label} | {tile} | {" / ".join(shares)} | {" / ".join(compact)} |' in doc
        if case in ("7+9", "copy4"):
            assert " and ".join(shares) in readme
    assert kernels == data["kernels"] == 369399 and answers == data["checked_responses"] == 224
    for build in data["isolated_builds"].values():
        assert build["gpu_executed"] is build["serving_authorized"] is False
        assert len(set(build["device_code_sha256"].values())) == 3


def test_replay_claims_do_not_imply_equal_gpu_time():
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    replay = json.loads((RESULTS / "rtx-a6000-search-replay.json").read_bytes())
    assert replay["equal_gpu_time_verified"] is replay["performance_evidence"] is False
    assert replay["same_order_as_historical_mean"] is True
    assert replay["eligible_count"] == 9
    for k in (1, 2):
        point = next(row for row in replay["curve"] if row["alternatives"] == k)
        for method in ("ranked", "random"):
            assert f'{100 * (1 - point["eligible"][method]["ratio"]):.2f}%' in doc
