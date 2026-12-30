"""Keep a rejected deployment and archived comparisons out of the 35B result."""
import json
from pathlib import Path

from measurement_archive import study_history

from lab.pk1.score_archive import ARCHIVE, compare

ROOT = Path(__file__).resolve().parents[2]


def check_comparisons(readme):
    history = study_history(ROOT)
    assert "](docs/MEASUREMENT_HISTORY.md#earlier-vllm-comparisons)" in readme
    assert "### Qwen3-32B on one A100 against vLLM" not in readme
    archived = history.split("## Earlier vLLM comparisons\n", 1)[1]
    a100 = archived.split("### Qwen3-32B on one A100 against vLLM\n")[1].split("\n### ", 1)[0]
    archive = compare(ARCHIVE / "a100-ironmule-http-20261212-swift.jsonl")
    assert archive["matches_quality_at_all_loads"]
    for width, data in archive["clients"].items():
        iron = data["ironmule_median"]
        refs = data["vllm_medians_by_pod"]
        fast = max(refs.values(), key=lambda row: row["tok_s"])
        ratio = (iron["tok_s"] / fast["tok_s"] - 1) * 100
        assert f'| {width} | {iron["tok_s"]:.2f} | {refs[21]["tok_s"]:.2f} |' in a100
        assert f'| {fast["tok_s"]:.2f} | {ratio:+.2f}% |' in a100
        assert f'| {width} | {iron["ttft_p50_ms"]:.1f} | {fast["ttft_p50_ms"]:.1f} |' in a100
        if width == 1:
            gap = iron["ttft_p50_ms"] - fast["ttft_p50_ms"]
            assert f"vLLM started replying {gap:.1f} ms sooner" in a100
    lab = readme.split("## How much faster?\n")[1].split("\n## ", 1)[0]
    study, comparison = lab.split("### IronMule vs. vLLM\n")
    assert "two IronMule controls" in study and "Qwen3.5-35B-A3B Q4_K_M" in study and "RTX A6000" in study
    assert "No matching vLLM run is available" in comparison
    drift = json.loads((ROOT / "lab/portable_gpu/results/qwen3-32b-a40-drift-20261230.json").read_bytes())
    assert drift["status"] == "rejected" and drift["allow_comparison"] is False
    assert drift["reason"] == "w4_table_changed_across_restarts"
    assert "Qwen3-32B" in comparison and "A40" in comparison and "Both comparisons were rejected" in comparison
    assert "](docs/MEASUREMENT_HISTORY.md#why-the-a40-comparison-was-rejected)" in comparison
    rejection = history.split("### Why the A40 comparison was rejected\n")[1].split("\n### ", 1)[0]
    assert "](../lab/portable_gpu/results/qwen3-32b-a40-drift-20261230.json)" in rejection
    assert "Neither comparison has a winner." in rejection


def test_readme_vllm():
    check_comparisons((ROOT / "README.md").read_text())
