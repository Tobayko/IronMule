"""Disjoint prefill costs and hypothetical savings on the pinned A6000 capture.

For each family i, let d_i = mean(pair_i) - mean(single_i). If the same
fraction f_i of that family's time disappears on both sides, the remaining
gap is D - sum(f_i * d_i). Only positive d_i can help. This is bookkeeping
on kernel durations with other costs fixed, not a latency or throughput model.
"""

from __future__ import annotations

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_delta_gpu as delta
from . import dream_prompt_gpu as prompt
from . import generation_bundle

J8 = "mul_mat_q:12"
GDN = "gated_delta_net_cuda"
SHAPES = {
    "7+9": {110: 2, 55: 1, 26: 2},
    "tail2": {55: 1, 26: 1},
    "2+14": {52: 1},
    "mixed16": {52: 1},
}


def _need(ok, what):
    if not ok:
        raise ValueError(f"unverified cold profile ({what})")


def _family(symbol):
    # Compare like operations across dispatch changes. In particular type 8
    # changes tile size, and its stream-K fixup is a separate kernel.
    stem = symbol.removeprefix("void ").split("<", 1)[0].split("(", 1)[0]
    if stem == "mul_mat_q":
        kind = symbol.split("(ggml_type)", 1)[-1].split(",", 1)[0]
        _need(kind in {"8", "12", "13"}, "MMQ type")
        if kind == "12":
            _need(symbol.startswith(prompt.SYMBOL + "("), "J8 identity")
        return f"{stem}:{kind}"
    if stem == GDN:
        _need(symbol == delta.VECTOR, "GDN identity")
    return stem


def _calls(wave, release):
    groups = {rows: [] for rows in SHAPES[release]}
    for b in wave["batches"]:
        rows = b["prompt"]
        if not rows:
            continue
        if rows not in groups:
            _need(
                release != "tail2"
                and not (release == "7+9" and rows == 52)
                and not (release in prompt.OTHER and rows == 26),
                "unexpected pair",
            )
            continue
        _need(
            b["decode"] == 0 and b["logits"] == (2 if rows in (52, 110) else 1),
            "prefill marker",
        )
        cost, count = Counter(), Counter()
        for _, ns, idx in b["events"]:
            symbol, grid, block = wave["symbols"][idx]
            name = _family(symbol)
            if name == J8:
                _need(grid == [256 + rows, 8, 1] and block == [32, 8, 1], "J8 geometry")
            cost[symbol] += ns
            count[name] += 1
        _need(count[J8] == 39 and count[GDN] == delta.PER_GROUP, "launch count")
        groups[rows].append(cost)
    _need({n: len(g) for n, g in groups.items()} == SHAPES[release], "coverage")
    return groups


def _mean(calls):
    total = sum(calls, Counter())
    return Counter({name: ns / len(calls) for name, ns in total.items()})


def _families(symbols):
    costs = Counter()
    for symbol, ns in symbols.items():
        costs[_family(symbol)] += ns
    return costs


def _bounds(difference):
    """For one comparison, allow any subset of families to improve for free."""
    gap = sum(difference.values())
    _need(gap > 0, "nonpositive reference gap")
    ranked = sorted((ns for ns in difference.values() if ns > 0), reverse=True)
    total = sum(ranked)
    # Strict improvement. Even removing the whole gap would only tie.
    removed = 0
    minimum = None
    for n, ns in enumerate(ranked, 1):
        removed += ns
        if removed > gap:
            minimum = n
            break
    return {
        "gap_ns": gap,
        "groups": len(difference),
        "largest_delta": max(difference, key=difference.get),
        "gap_if_best_family_free_ns": gap - ranked[0],
        "single_family_can_beat": ranked[0] > gap,
        "minimum_families": minimum,
        "positive_delta_ns": total,
        "max_saving_fraction_must_exceed": gap / total,
        "gap_if_all_mmq_free_ns": gap
        - sum(
            d
            for name, d in difference.items()
            if name.removeprefix("void ").startswith("mul_mat_q")
        ),
    }


def _contrast(pair, single, prior, j8):
    left, right = _mean(pair), _mean(single)
    p, s = _families(left), _families(right)
    for side, calls, means in (("pair", pair, p), ("single", single, s)):
        _need(
            prior[side]
            == {
                "calls": len(calls),
                "mean_kernel_ns": sum(means.values()),
                "mean_gdn_ns": means[GDN],
            }
            and j8[side] == {"groups": len(calls), "sum_ns": means[J8] * len(calls)},
            "independent projections",
        )
    # Counter subtraction drops negative terms, which would bias this bound.
    names = sorted(p.keys() | s.keys())
    diff = {k: p[k] - s[k] for k in names}
    bounds = _bounds(diff)
    gap = bounds["gap_ns"]
    # Finer sensitivity: permit different savings even for disjoint tile
    # specializations of the same operation. Shared symbols still share f_i.
    fine = _bounds({k: left[k] - right[k] for k in sorted(left.keys() | right.keys())})
    _need(
        fine["gap_ns"] == gap
        and fine["positive_delta_ns"] >= bounds["positive_delta_ns"],
        "family conservation",
    )
    return {
        "pair_kernel_ns": [sum(c.values()) for c in pair],
        "single_kernel_ns": [sum(c.values()) for c in single],
        "families": {
            k: {"pair_mean_ns": p[k], "single_mean_ns": s[k], "difference_ns": diff[k]}
            for k in names
        },
        "shared_savings": bounds,
        "by_exact_symbol": fine,
        "pair_only": {
            "j8_fraction_must_exceed": gap / p[J8],
            "families_with_cost_above_gap": sorted(k for k in names if p[k] > gap),
        },
    }


def _seed(archive, seed, prior, j8):
    waves = {r: _calls(json.loads(archive.read(f"{seed}-{r}.json")), r) for r in SHAPES}
    staggered = waves["7+9"]
    return {
        "same_wave_55": _contrast(
            staggered[110], staggered[55], prior["same_wave_55"], j8["same_wave_55"]
        ),
        "cross_wave_26": {
            r: _contrast(
                waves[r][52],
                staggered[26],
                prior["cross_wave_26"][r],
                j8["cross_wave_26"][r],
            )
            for r in prompt.OTHER
        },
        "tail2_singles_ns": {
            str(n): dict(_families(items[0])) for n, items in waves["tail2"].items()
        },
    }


def analyze(path):
    """Replay the complete V77 check, then project only the same pinned bytes."""
    path = Path(path).absolute()
    prior = delta.verify_archive(path)
    j8 = prompt.analyze()
    raw = generation_bundle._read(path, 4 << 20)
    _need(
        sha(raw) == prior["capture_sha256"] == j8["capture_sha256"] == delta.CAPTURE,
        "archive digest",
    )
    with ZipFile(BytesIO(raw)) as archive:
        seeds = {
            s: _seed(archive, s, prior["seeds"][s], j8["seeds"][s])
            for s in prior["seeds"]
        }
    return {
        "capture_sha256": delta.CAPTURE,
        "model": prior["model"],
        "hardware": prior["hardware"],
        "seeds": seeds,
        "scope": "Archived sums of CUDA kernel durations per prefill call, not elapsed time. "
        "Families group by operation and split mul_mat_q by GGML type across tile sizes. "
        "All MMQ includes the separate stream-K fixup. The exact-symbol sensitivity "
        "allows tile-specific savings, still shared across all grids of one symbol.",
        "limits": "7+9 has two 110-row pairs and one different 55-row single. "
        "Its two 26-row singles have no 52-row pair. The 52-row references "
        "change arrivals to 2+14 or mixed16. tail2 has only a 55 and a 26 single.",
        "assumptions": "Compare mean pair against mean of one single, with all other costs fixed. "
        "Each shared fractional saving applies to both sides of that family. "
        "The separate pair-only bound leaves the single unchanged. "
        "Neither accounts for scheduling, overlap, occupancy changes or interference.",
        "matched_prompts": False,
        "ttft_measured": False,
        "http_comparison": False,
        "causal_proof": False,
        "performance_evidence": False,
        "serving_authorized": False,
        "launch_authorized": False,
        "g2": False,
    }
