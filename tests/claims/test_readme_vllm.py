"""Recompute the public comparison and keep the two hardware studies separate."""
from pathlib import Path

from lab.pk1.score_archive import ARCHIVE, compare


def check_comparisons(readme):
    a100 = readme.split("### Qwen3-32B on one A100 against vLLM\n")[1].split("\n### ", 1)[0]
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
    lab = readme.split("### RTX A6000 lab test with Qwen3.5-35B-A3B Q4_K_M\n")[1].split("\n### ", 1)[0]
    assert "No matching vLLM run is available" in lab.split("|", 1)[0]
    assert "two IronMule controls" in lab
    assert "(#qwen3-32b-on-one-a100-against-vllm)" in lab


def test_readme_vllm():
    check_comparisons((Path(__file__).resolve().parents[2] / "README.md").read_text())
