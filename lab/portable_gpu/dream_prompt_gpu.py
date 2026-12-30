"""Read-only shape contrasts from the published A6000 CUPTI projection.

A shape contributes the sum of one MMQ symbol's device events. Dividing by
the number of 39-launch groups gives a mean for that shape. No request IDs,
per-call clocks, arrival order or paired intervention survive this projection.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import generation_bundle, profile_routes

DATA = Path(__file__).parent / "results" / "rtx-a6000-cupti-20261221.json"
PIN = "66db60694edf00d7bb0f5c3c2aa509c3660f91fba421a4e640e8530a9ba84374"
SYMBOL = "void mul_mat_q<(ggml_type)12, 8, false, (ggml_prec)30, true, false>"
# First 16 in kernel_profile.panel, independently checked against the public
# 35B service projection. Only equal-length, cold one- and two-prompt calls.
WIDTHS = {
    44021: {26: 2, 27: 1, 30: 3, 31: 4, 35: 1, 55: 5},
    44117: {26: 2, 27: 1, 30: 1, 31: 6, 35: 1, 55: 5},
}
OTHER = ("2+14", "mixed16")


def _need(ok, why):
    if not ok:
        raise ValueError(f"unverified A6000 prompt profile ({why})")


def _shapes(wave, widths):
    """Match the whole histogram before attributing any row to a width."""
    _need(
        wave["responses_per_pass"] == 16
        and wave["outside"] == {"count": 0, "duration_ns": 0}
        and set(wave["phases"]) == {"prefill", "decode"},
        "wave",
    )
    phase = wave["phases"]["prefill"]
    _need(phase["leader"] == SYMBOL, "prefill symbol")
    result = {}
    observed = Counter()
    for launch in phase["leading_shapes"]:
        x, y, z = launch["grid"]
        count, ns = launch["count"], launch["ns"]
        _need(
            type(x) is int
            and encode([y, z, launch["block"]]) == b"[8,1,[32,8,1]]"
            and type(count) is int
            and count > 0
            and count % profile_routes.LAYERS == 0
            and type(ns) is int
            and ns > 0,
            "launch",
        )
        # With eight routed slots and tile width eight, grid.x = 256 + rows.
        rows = x - profile_routes.EXPERTS
        fits = [(n, size) for n in widths for size in (1, 2) if size * n == rows]
        _need(len(fits) == 1 and rows not in result, "ambiguous or duplicate shape")
        width, size = fits[0]
        groups = count // profile_routes.LAYERS
        observed[width] += groups * size
        result[rows] = {"groups": groups, "sum_ns": ns}
    _need(
        observed == widths
        and sum(k * n for k, n in observed.items()) == wave["prompt_tokens"]
        and sum(r["groups"] for r in result.values()) == phase["calls"]
        and sum(r["sum_ns"] for r in result.values()) == phase["leader_ns"]
        and phase["leader_ns"] <= phase["families_ns"]["MMQ"] <= phase["sum_ns"],
        "incomplete prompt coverage",
    )
    return result


def _contrast(pair, single):
    p = pair["sum_ns"] / pair["groups"]
    s = single["sum_ns"] / single["groups"]
    return {
        "pair": pair,
        "single": single,
        "pair_mean_ns": p,
        "single_mean_ns": s,
        "difference_ns": p - s,
    }


def _seed(waves, seed):
    data = {k: _shapes(waves[f"{seed}-{k}"], WIDTHS[seed]) for k in ("7+9", *OTHER)}
    staggered = data["7+9"]
    _need(
        55 in staggered
        and 110 in staggered
        and 26 in staggered
        and 52 not in staggered
        and all(52 in data[k] and 26 not in data[k] for k in OTHER),
        "changed pairing",
    )
    return {
        "same_wave_55": _contrast(staggered[110], staggered[55]),
        "cross_wave_26": {k: _contrast(data[k][52], staggered[26]) for k in OTHER},
    }


def analyze():
    """Summarize measured CUDA activity. Never infer TTFT or service speedup."""
    raw = generation_bundle._read(DATA, 128 << 10)
    _need(sha(raw) == PIN, "projection digest")
    doc = json.loads(raw)
    _need(
        doc["version"] == "direct-ggml-profile-v1"
        and doc["capture_sha256"] == profile_routes.PROFILE
        and doc["model"] == "Qwen3.5-35B-A3B-Q4_K_M"
        and doc["hardware"]["gpu"] == "NVIDIA RTX A6000"
        and doc["hardware"]["cc"] == "8.6"
        and doc["selected_width"] == profile_routes.TOP_K == 8
        and doc["seeds"] == list(WIDTHS)
        and doc["checked_responses"] == 224
        and doc["unassigned_events"] == 0
        and doc["http_comparison"]
        is doc["kernel_speedup_measured"]
        is doc["serving_authorized"]
        is False,
        "protocol",
    )
    return {
        "projection_sha256": PIN,
        "capture_sha256": doc["capture_sha256"],
        "hardware": doc["hardware"],
        "model": doc["model"],
        "symbol": SYMBOL,
        "phase": "prefill",
        "launches_per_group": profile_routes.LAYERS,
        "scope": "Archived summed device time for one MMQ symbol. Multiple groups are averaged. The 26-row singles occur in 7+9 and the 52-row pairs only in other release patterns.",
        "seeds": {str(s): _seed(doc["waves"], s) for s in WIDTHS},
        "matched_prompts": False,
        "ttft_measured": False,
        "http_comparison": False,
        "causal_proof": False,
        "g2": False,
        "launch_authorized": False,
        "serving_authorized": False,
    }
