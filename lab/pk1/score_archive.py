"""Compare one IronMule http_bench.py run to archived Qwen3-32B A100 SXM4 AWQ measurements.

Run http_bench.py with --engine ironmule --repeats 3 --quality and default seed,
widths and generation limit. Then run python -m lab.pk1.score_archive ironmule.jsonl.
Repeat indices match the prompt schedule only. The archive has aggregate token
counts only. Verify device, model and rendered input token IDs separately.
The +10% check uses the reported median rates before rounding any ratio.
Time gaps are inferred from the fixed output counts and those rates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path
from statistics import median

ARCHIVE = Path(__file__).with_name("results")
PODS = (17, 19, 20, 21)
WIDTHS = (1, 8, 32)
REPEATS = range(3)
METRICS = ("tok_s", "ttft_p50_ms", "ttft_p95_ms")
DETAILS = {"seed", "prompt_sha256", "prompt_lengths", "generation", "missed"}


def check_details(row, where):
    from ironmule.factual_gate import cases
    from ironmule_product.compare import performance_prompts

    seed = 20261119 + row["repeat"] * 1009 + row["width"]
    n = max(8, row["width"])
    prompts = performance_prompts(seed, row["width"], n)
    if type(row["seed"]) is not int or row["seed"] != seed:
        raise ValueError(f"{where} unexpected workload seed")
    if row["prompt_sha256"] != hashlib.sha256(json.dumps(prompts).encode()).hexdigest():
        raise ValueError(f"{where} prompt digest differs from the scheduled workload")
    # Qwen3-32B short chat and document lengths in evidence/comparison/qwen3-32b-l40s-native-awq-20261118.json.
    lengths, generation = row["prompt_lengths"], row["generation"]
    if lengths != [33, 444] * (n // 2) or any(type(x) is not int for x in lengths):
        raise ValueError(f"{where} unexpected per-request prompt lengths")
    if generation != [[32, "length"]] * n or any(type(x[0]) is not int for x in generation):
        raise ValueError(f"{where} expected each request to reach the 32-token limit")
    missed = row["missed"]
    if not isinstance(missed, list) or missed != [c.key for c in cases(seed) if c.key in missed]:
        raise ValueError(f"{where} invalid or duplicate missed question IDs")
    if row["quality"] != f"{18 - len(missed)}/18":
        raise ValueError(f"{where} factual score disagrees with missed question IDs")


def load(path, engine):
    rows = {}

    def unique_fields(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError(f"{where} duplicate JSON field")
        return record

    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        where = f"{path.name} line {line_number}"
        row = json.loads(line, object_pairs_hook=unique_fields)
        if not isinstance(row, dict) or row.get("engine") != engine:
            raise ValueError(f"{where} expected {engine}")
        w, r = row.get("width"), row.get("repeat")
        rep, index = divmod(len(rows), len(WIDTHS))
        if type(w) is not int or type(r) is not int or rep not in REPEATS or (w, r) != (WIDTHS[index], rep):
            raise ValueError(f"{where} expected widths 1,8,32 in order for each of three repeats")
        # Every group of eight prompts in the archived workload used 1,908 input tokens.
        n = max(8, w)
        for key, count in (("prompt_tokens", 1908 * (n // 8)), ("tokens", 32 * n)):
            if type(row.get(key)) is not int or row[key] != count:
                raise ValueError(f"{where} expected {count} {key}")
        if not re.fullmatch(r"(?:[0-9]|1[0-8])/18", str(row.get("quality"))) or (
                engine == "vllm" and row["quality"] != "18/18"):
            raise ValueError(f"{where} missing or invalid factual score")
        details = DETAILS.intersection(row)
        if (details and details != DETAILS) or (rows and bool(details) != ("seed" in rows[1, 0])):
            raise ValueError(f"{where} partial or mixed per-request reporting")
        if details:
            check_details(row, where)
        if not all(type(row.get(k)) in (int, float) and 0 < row[k] < math.inf for k in (*METRICS, "wall_s")):
            raise ValueError(f"{where} missing or invalid timing")
        rate, wall = row["tok_s"], row["wall_s"]
        if not row["ttft_p50_ms"] <= row["ttft_p95_ms"] <= 1000 * wall + .55:
            raise ValueError(f"{where} inconsistent TTFT")
        # The recorded rate and duration are rounded independently to .01 tok/s and .001 s.
        if not (rate - .005) * (wall - .0005) <= row["tokens"] <= (rate + .005) * (wall + .0005):
            raise ValueError(f"{where} inconsistent rate and wall time")
        if not isinstance(row.get("label"), str) or (rows and row["label"] != rows[1, 0]["label"]):
            raise ValueError(f"{where} missing or mixed labels")
        rows[w, r] = row
    if len(rows) != len(WIDTHS) * len(REPEATS):
        raise ValueError(f"{path.name} requires all three repeats at 1, 8 and 32 clients")
    return rows


def medians(rows, width):
    return {key: median(rows[width, rep][key] for rep in REPEATS) for key in METRICS}


def ratios(candidate, reference):
    return {key: round(candidate[key] / reference[key], 6) for key in METRICS}


def target_check(current, reference, tokens, quality):
    """Compare reported decimal medians. A positive time gap means a slower candidate."""
    rate = Decimal(str(current["tok_s"]))
    target = Decimal(str(reference["tok_s"])) * Decimal("1.10")
    budget = 1000 * tokens / target
    gap = 1000 * tokens / rate - budget
    p95_gap = Decimal(str(current["ttft_p95_ms"])) - Decimal(str(reference["ttft_p95_ms"]))
    return {
        "target_tok_s": float(target),
        "target_wave_ms": float(budget),
        "wave_gap_ms": float(gap),
        "ttft_p95_gap_ms": float(p95_gap),
        "throughput_met": rate >= target,
        "ttft_p95_no_worse": p95_gap <= 0,
        "matches_quality": quality,
        "meets_all": rate >= target and p95_gap <= 0 and quality,
    }


def compare(path):
    run = load(path, "ironmule")
    archive = {pod: load(ARCHIVE / f"a100-vllm-awq-pod{pod}.jsonl", "vllm") for pod in PODS}
    loads = {}
    for width in WIDTHS:
        current = medians(run, width)
        baseline = {pod: medians(rows, width) for pod, rows in archive.items()}
        quality = all(run[width, r]["quality"] == "18/18" for r in REPEATS)
        loads[width] = {
            "ironmule_median": current,
            "vllm_medians_by_pod": baseline,
            "vllm_median_range": {k: [fn(pod[k] for pod in baseline.values()) for fn in (min, max)]
                                  for k in METRICS},
            "ratio_of_medians_vs_pod21": ratios(current, baseline[21]),
            "ratio_vs_highest_archived_rate": round(
                current["tok_s"] / max(p["tok_s"] for p in baseline.values()), 6),
            "matches_quality": quality,
            "plus_10_percent_by_pod": {
                pod: target_check(current, reference, run[width, 0]["tokens"], quality)
                for pod, reference in baseline.items()
            },
            "repeats": [
                {**{k: run[width, r][k] for k in ("repeat", "tokens", "prompt_tokens", "quality", *METRICS,
                                                  "seed", "missed") if k in run[width, r]},
                 "ratio_vs_pod21": ratios(run[width, r], archive[21][width, r])}
                for r in REPEATS
            ],
        }
    checks = ("throughput_met", "ttft_p95_no_worse", "matches_quality", "meets_all")
    by_pod = {
        pod: {key: all(load["plus_10_percent_by_pod"][pod][key] for load in loads.values()) for key in checks}
        for pod in PODS
    }
    return {
        "scope": "Historical A100 comparison only. IronMule divided by archived vLLM AWQ. Lower first-content TTFT is better.",
        "ironmule_evidence": "per_request" if "seed" in run[1, 0] else "legacy_aggregates",
        "vllm_evidence": "legacy_aggregates",
        "label": run[1, 0]["label"],
        "matches_quality_at_all_loads": all(load["matches_quality"] for load in loads.values()),
        "above_all_archived_medians_on_throughput": all(
            load["ironmule_median"]["tok_s"] > load["vllm_median_range"]["tok_s"][1] for load in loads.values()),
        "plus_10_percent": {
            "scope": "Cross-pod comparison of reported medians. Different quantizations and legacy aggregate "
                     "counts prevent a paired deployment claim.",
            "rule": "At least 1.10 times the archived rate, p95 TTFT no higher and 18/18 in every wave.",
            "wave_gap_ms": "Fixed output count divided by candidate rate minus the same count divided by target "
                           "rate, in milliseconds. Positive means time to save.",
            "all_loads_by_pod": by_pod,
            "all_loads_and_pods": {key: all(outcome[key] for outcome in by_pod.values()) for key in checks},
        },
        "clients": loads,
    }


def summary(result):
    """Report each load independently. A higher rate can coexist with a worse first token or a failed answer."""
    lines = ["A100 SXM4, Qwen3-32B. Three-run medians against historical vLLM AWQ on other pods.",
             "Throughput in output tokens/s. First-content p95 in ms. Lower p95 is better.",
             "",
             "| Clients | IronMule | Pod 21 | Rate change | Pods 17, 19, 20, 21 | p95 IronMule | p95 pod 21 | Facts |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for width, load in result["clients"].items():
        measured = load["ironmule_median"]
        target = load["vllm_medians_by_pod"][21]
        lo, hi = load["vllm_median_range"]["tok_s"]
        change = f'{100 * (measured["tok_s"] / target["tok_s"] - 1):+.2f}%'
        if change == "+10.00%" and not load["plus_10_percent_by_pod"][21]["throughput_met"]:
            change = "<+10.00%"
        facts = ", ".join(row["quality"] for row in load["repeats"])
        lines.append(f"| {width} | {measured['tok_s']:.2f} | {target['tok_s']:.2f} | {change} | "
                     f"{lo:.2f}–{hi:.2f} | {measured['ttft_p95_ms']:.1f} | {target['ttft_p95_ms']:.1f} | {facts} |")
    goal = result["plus_10_percent"]
    lines.extend(["", "## Historical +10% targets", "", goal["rule"], goal["scope"],
                  "Wave gaps use fixed output counts and reported rates. Positive gaps are milliseconds to save.",
                  "", "| Pod | Clients | Target tok/s | Wave budget ms | Wave gap ms | p95 gap ms | Rate met | All met |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for pod in PODS:
        for width, load in result["clients"].items():
            check = load["plus_10_percent_by_pod"][pod]
            lines.append(f"| {pod} | {width} | {check['target_tok_s']:.3f} | {check['target_wave_ms']:.2f} | "
                         f"{check['wave_gap_ms']:+.2f} | {check['ttft_p95_gap_ms']:+.1f} | "
                         f"{'yes' if check['throughput_met'] else 'no'} | {'yes' if check['meets_all'] else 'no'} |")
    lines.append("")
    for key, name in (("throughput_met", "the +10% rate"), ("meets_all", "all three checks")):
        passed = [str(pod) for pod, checks in goal["all_loads_by_pod"].items() if checks[key]]
        details = f" ({', '.join(passed)})" if passed else ""
        lines.append(f"IronMule met {name} at every load against {len(passed)} of {len(PODS)} archived pods{details}.")
    if result["ironmule_evidence"] == "legacy_aggregates":
        lines.append("\nThe candidate file has aggregate token counts only.")
    if not result["matches_quality_at_all_loads"]:
        lines.append("\nQuality check failed. At least one wave missed a factual question.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ironmule", type=Path)
    parser.add_argument("--summary", action="store_true", help="Print a short Markdown comparison instead of JSON")
    args = parser.parse_args()
    try:
        result = compare(args.ironmule)
        print(summary(result) if args.summary else json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
