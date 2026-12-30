"""Render reproducible README tables from audited comparator reports.

Use one column per engine. Ratios compare like amounts of generated work.
First-token time and short answer checks remain visible on every load.
No result of this command qualifies a worker.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import paired_audit as audit
from . import paired_memory as memory


def _table(rows):
    lines = [
        "| Clients | IronMule tok/s | vLLM tok/s | Paired rate | IronMule p95 ms | vLLM p95 ms | Correct out of 54, IM / vLLM |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in audit.WIDTHS:
        entry = rows[str(n)]
        left, right = (entry[k] for k in audit.ENGINES)
        ratio = entry["median_paired_tps_ratio"]
        value = f"{ratio:.2f}×" if ratio is not None else "unequal work"
        audit.require(left["graded"] == right["graded"] == 54, "incomplete answers")
        lines.append(
            f"| {n} | {left['tokens_per_second']:.2f} | {right['tokens_per_second']:.2f} | {value} "
            f"| {left['ttft_p95_ms']:,.1f} | {right['ttft_p95_ms']:,.1f} "
            f"| {left['correct']} / {right['correct']} |"
        )
    quality = []
    for engine in audit.ENGINES:
        quality.append(sum(e[engine]["correct"] for e in rows.values()))
    lost, gained = (sum(e[key] for e in rows.values()) for key in ("lost", "gained"))
    audit.require(quality[0] - quality[1] == gained - lost, "changed answer pairs")
    lines.extend(
        [
            "",
            f"IronMule answered {quality[0]}/324 correctly. vLLM answered {quality[1]}/324 correctly.",
            f"IronMule missed {lost} that vLLM got right and answered {gained} that vLLM missed.",
        ]
    )
    return "\n".join(lines)


def render(calibration, gguf, awq=None):
    """Check all artifacts before emitting any part of either table."""
    status = memory.verify(calibration, gguf, awq)
    results = (
        audit.together(gguf, awq) if awq is not None else {"gguf": audit.audit(gguf)}
    )
    mode = status["runs"]["gguf"][0]["mode"]
    server = "stock GGML" if mode == "stock" else f"W4 ({mode})"
    gpu = calibration["device"]
    sections = [
        f"### Qwen3-32B on one {gpu}",
        f"IronMule used {server}. The first table compares it with vLLM 0.11.0 using the identical Q4_K_M file.",
        (
            "The rates are totals across clients. Each column gives the median of three runs. "
            "The wait columns show the p95 time in milliseconds until the reply begins. "
            "The paired rate is the median of the three IronMule / vLLM ratios. "
            "It requires matching token counts and stop reasons in every pair."
        ),
        "**Same GGUF on both servers**",
        _table(results["gguf"]["loads"]),
    ]
    if awq is not None:
        loader, dtype = results["awq"]["identity"]["vllm_loader"]
        sections.extend(
            [
                f"**Different weight files. IronMule used Q4_K_M and vLLM used `{loader}` with `{dtype}`.**",
                _table(results["awq"]["loads"]),
            ]
        )
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--awq", type=Path)
    args = parser.parse_args()
    reports = [
        audit.read(p) for p in (args.calibration, args.gguf, args.awq) if p is not None
    ]
    print(render(*reports), end="")


if __name__ == "__main__":
    main()
