"""Recompute the short-prompt study table from both controls and every load."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from measurement_archive import study_history

ROOT = Path(__file__).resolve().parents[2]
RESULTS = "lab/portable_gpu/results/rtx-a6000-mixed-cuda-20261219.json"
HIGHER = {"output_tps", "per_user_tps", "requests_per_s"}
LOWER = {"ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms"}
LOADS = {"2", "4", "8", "16", "aggregate", "quality"}


def test_mixed_cuda_numbers_and_vetoes():
    raw = (ROOT / RESULTS).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "1d2e9eb1359617c2bba93fdc2c4b657df75b03747afcddf8d87eeadcb5d3f07a"
    study = json.loads(raw)
    assert study["model"] == "Qwen3.5-35B-A3B-Q4_K_M"
    assert study["hardware"]["gpu"] == "NVIDIA RTX A6000"
    assert study["runtime"]["mixed_cuda"] == "short-mmq-v1"
    assert study["runtime"]["mixed_lead"] == "staggered-lead-v2"
    assert study["controls"] == ["A", "AA"] and study["candidate"] == "B"
    assert study["audit_verified"] and study["rollback_verified"] and not study["import_authorized"]
    assert study["answers_checked"] == 2544 and study["promotions"] == 1
    assert len(study["comparisons"]) == 4
    section = study_history(ROOT).split("### Mixed prompts on RTX A6000\n", 1)[1].split("\n### ", 1)[0]
    log = (ROOT / "docs/LAB.md").read_text().split("Generated short and long CUDA layouts on RTX A6000\n", 1)[1]
    assert RESULTS in section and "G1 remains the last qualified worker" in section
    assert "2,544 HTTP answers" in section and "CPU coverage only" in section
    expressions = set()
    for i, stage in enumerate(study["comparisons"]):
        assert stage["parent"] == ("G1" if i else "original")
        assert stage["answers_correct"] == 636 and stage["mixed_answers_correct"] == 108
        assert stage["matched"] and 0 < stage["max_perplexity_ratio_upper"] < 1.005
        assert stage["output_floor"] >= (0.02 if i else 0.01)
        assert [x["order"] for x in stage["timings"]] == [["A", "B", "AA"], ["B", "A", "AA"]]
        if i:
            assert stage["selection"] == "adaptive_search"
            expressions.add(tuple(stage["short_layout_bits"]))
        values = {load: [] for load in ("aggregate", "quality")}
        passed = True
        for index, order in enumerate(stage["timings"]):
            observed = order["arrivals"]["B"]["quality"]["short_mmq_calls_by_wave"]
            assert observed == stage["short_mmq_calls_by_order_and_wave"][index]
            assert len(observed) == 2 and all((v > 0 if i else v == 0) for v in observed)
            assert set(order["relative_gains"]) == LOADS
            for load in LOADS:
                arms = [order["per_load"][k][load] for k in ("A", "AA", "B")]
                assert set(order["relative_gains"][load]) == HIGHER | LOWER
                for metric in HIGHER | LOWER:
                    x, y, b = [m[metric] for m in arms]
                    assert all(math.isfinite(v) and v > 0 for v in (x, y, b))
                    gain = b / max(x, y) - 1 if metric in HIGHER else 1 - b / min(x, y)
                    assert order["relative_gains"][load][metric] == pytest.approx(gain, abs=1e-12)
                    passed &= gain >= 0
            for load, pairs in values.items():
                group = order["per_load"]
                tps = max(group[k][load]["output_tps"] for k in ("A", "AA"))
                ttft = min(group[k][load]["ttft_p50_ms"] for k in ("A", "AA"))
                b = group["B"][load]
                pairs.append((b["output_tps"] / tps - 1, b["ttft_p50_ms"] / ttft - 1))
            speed, time_change = values["aggregate"][-1]
            passed &= speed > stage["output_floor"] and (not i or time_change < -0.01)
        assert stage["qualified"] is passed and passed is (i == 0)
        if i:
            assert any(speed < 0 for speed, _ in values["quality"])
        label = f"Trial {i} vs. G1" if i else "G1 vs. original"
        cells = [" / ".join(f"{n:+.2%}" for n in pair) for pairs in values.values() for pair in zip(*pairs, strict=True)]
        row = "| " + " | ".join([label, *cells]) + " |"
        assert section.count(row) == log.count(row) == 1
    assert len(expressions) == 3
