"""Reproduce the two gated delta kernel contributions to a pinned A6000 trace.

The public summary groups these symbols into "other". The smaller projection
here is derived from the exact raw archive, independently reproducible with
verify_archive(path). Shape attribution needs the native batch markers.
"""

from __future__ import annotations

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_prompt_gpu as prompt
from . import generation_bundle, profile_dream

CAPTURE = "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff"
PIN = "846eedef8fc126823db9286df12132c51834710053c5f57dea0e15b4d4a05718"
VECTOR = (
    "void gated_delta_net_cuda<128, false, false, 4>(float const*, float const*, "
    "float const*, float const*, float const*, float const*, float*, float*, "
    "long, long, long, long, long, long, long, long, long, long, long, long, "
    "uint3, uint3, float, long, int)"
)
MMA = (
    "void ggml_cuda_gated_delta_net_mma::gdn_single<16, 128, 1>(ggml_cuda_gdn_mma_args)"
)
PER_GROUP = 30


def _need(condition, why):
    if not condition:
        raise ValueError(f"unverified GDN capture ({why})")


def _batch(b, symbols):
    """Grid Y counts streams for VECTOR only. Multiple grids can share a decode step."""
    rows, decode, logits = b["prompt"], b["decode"], b["logits"]
    _need(bool(rows) != bool(decode), "joint or empty batch")
    widths = Counter()
    duration = 0
    for _, ns, index in b["events"]:
        name, grid, block = symbols[index]
        if "delta" not in name and "gdn" not in name:
            continue
        if rows == 298:
            _need(
                name == MMA
                and grid == [64, 1, 1]
                and block == [32, 8, 1]
                and logits == 2,
                "copy MMA",
            )
            width = 2
        else:
            width = grid[1]
            _need(
                name == VECTOR
                and grid == [32, width, 8]
                and block == [32, 4, 1]
                and 1 <= width <= 16,
                "vector geometry",
            )
        widths[width] += 1
        duration += ns
    _need(
        widths and all(n % PER_GROUP == 0 for n in widths.values()),
        "incomplete launch group",
    )
    if rows:
        _need(
            widths == {logits: PER_GROUP} and logits in (1, 2) and rows % logits == 0,
            "prefill width",
        )
    else:
        _need(
            sum(w * n for w, n in widths.items())
            == PER_GROUP * decode
            == PER_GROUP * logits,
            "decode width",
        )
    return sum(widths.values()), duration


def _project(wave):
    count = elapsed = 0
    prefill = []
    for b in wave["batches"]:
        n, ns = _batch(b, wave["symbols"])
        if b["prompt"]:
            prefill.append((b["prompt"], ns, sum(d for _, d, _ in b["events"])))
        else:
            count += n
            elapsed += ns
    return count, elapsed, tuple(prefill)


# Decode launch count and summed ns, then (prompt rows, GDN ns, all kernel ns)
# in native prefill call order. Each prefill contributes exactly 30 launches.
_DATA = {
    "44021-copy2": (240, 2086174, ((298, 3211150, 67848144),)),
    "44021-copy4": (240, 6555058, ((298, 3216937, 67695314), (298, 3284083, 68261463))),
    "44021-mixed16": (
        300,
        9505355,
        (
            (52, 1484770, 30255071),
            (60, 1691813, 32961876),
            (62, 1748262, 31699153),
            (62, 1745896, 31963020),
            (110, 2894278, 43799440),
            (110, 2935292, 43906752),
            (30, 833596, 24984316),
            (35, 961701, 26841559),
            (55, 1522222, 33210440),
            (27, 736462, 24299676),
        ),
    ),
    "44021-2+14": (
        390,
        8889412,
        (
            (55, 1503589, 33129032),
            (31, 856549, 25201881),
            (52, 1511845, 30545754),
            (60, 1704643, 33080290),
            (62, 1758568, 31964081),
            (110, 2924116, 43920976),
            (110, 2945958, 43960802),
            (27, 762309, 24594769),
            (30, 826673, 24899596),
            (31, 848459, 25151465),
            (35, 951954, 26721271),
        ),
    ),
    "44021-7+9": (
        360,
        8892818,
        (
            (62, 1721477, 31452331),
            (110, 2928199, 43994788),
            (27, 762693, 24568309),
            (31, 858980, 25092324),
            (26, 711810, 23334522),
            (60, 1692985, 32947465),
            (110, 2936624, 43929468),
            (26, 743228, 24088413),
            (30, 831612, 24939659),
            (31, 853463, 25209605),
            (35, 956859, 26754526),
            (55, 1530329, 33282096),
        ),
    ),
    "44021-tail2": (150, 821879, ((55, 1597124, 33973443), (26, 755235, 24099138))),
    "44117-copy2": (240, 2081720, ((298, 3232326, 67910243),)),
    "44117-copy4": (240, 6554095, ((298, 3237579, 68139272), (298, 3304745, 68953762))),
    "44117-mixed16": (
        360,
        9305779,
        (
            (52, 1494247, 30364284),
            (62, 1758055, 31752932),
            (62, 1763848, 32362528),
            (62, 1755559, 31789277),
            (110, 2934601, 44073462),
            (110, 2967194, 44371868),
            (30, 846522, 25416853),
            (35, 974124, 26925210),
            (55, 1531211, 33209397),
            (27, 749403, 24413294),
        ),
    ),
    "44117-2+14": (
        420,
        8873557,
        (
            (55, 1501765, 33124436),
            (31, 867170, 25328626),
            (52, 1514824, 30543484),
            (62, 1751752, 32110659),
            (62, 1771779, 31715670),
            (110, 2938323, 44035956),
            (110, 2958580, 44424617),
            (27, 768838, 24621071),
            (30, 833382, 25298227),
            (31, 846472, 24990640),
            (35, 967497, 26864446),
        ),
    ),
    "44117-7+9": (
        390,
        8824415,
        (
            (62, 1722598, 31426722),
            (110, 2938092, 44129836),
            (27, 749670, 24435962),
            (31, 859839, 25443701),
            (26, 706083, 23277733),
            (62, 1728211, 31377969),
            (110, 2908686, 43835310),
            (26, 737746, 23984378),
            (30, 826393, 25209684),
            (31, 848037, 24996649),
            (35, 948516, 26686441),
            (55, 1520345, 33096892),
        ),
    ),
    "44117-tail2": (150, 799041, ((55, 1493189, 33188359), (26, 727166, 23775654))),
}


def _cost(launches, gdn, total):
    return {
        "gdn_launches": launches,
        "gdn_ns": gdn,
        "kernel_ns": total,
        "gdn_fraction": gdn / total,
    }


def _shape(rows, size):
    matches = [(ns, total) for n, ns, total in rows if n == size]
    _need(len(matches) == (2 if size in (110, 26) else 1), "mixed shape")
    return {
        "calls": len(matches),
        "mean_gdn_ns": mean(x for x, _ in matches),
        "mean_kernel_ns": mean(y for _, y in matches),
    }


def _contrast(joint, separate):
    # An optimistic accounting bound. Remove even unavoidable GDN work on
    # the joint side only, retaining the whole single and all other costs.
    return {
        "pair": joint,
        "single": separate,
        "extra_gdn_ns": joint["mean_gdn_ns"] - separate["mean_gdn_ns"],
        "gap_if_pair_gdn_free_ns": joint["mean_kernel_ns"]
        - joint["mean_gdn_ns"]
        - separate["mean_kernel_ns"],
    }


def _compare(table, seed):
    rows = table[f"{seed}-7+9"][2]
    _need(all(n != 52 for n, _, _ in rows), "unmatched pair")
    return {
        "same_wave_55": _contrast(_shape(rows, 110), _shape(rows, 55)),
        "cross_wave_26": {
            panel: _contrast(_shape(table[f"{seed}-{panel}"][2], 52), _shape(rows, 26))
            for panel in prompt.OTHER
        },
    }


def _report(table):
    _need(sha(encode(table)) == PIN, "batch projection")
    raw = generation_bundle._read(prompt.DATA, 128 << 10)
    _need(sha(raw) == prompt.PIN, "public projection")
    doc = json.loads(raw)
    _need(
        doc["capture_sha256"] == CAPTURE and table.keys() == doc["waves"].keys(),
        "capture identity",
    )
    waves = {}
    totals = Counter()
    for key, (n, ns, rows) in table.items():
        phases = doc["waves"][key]["phases"]
        pre = phases["prefill"]
        _need(
            len(rows) == pre["calls"]
            and sum(t for _, _, t in rows) == pre["sum_ns"]
            and sum(w for w, _, _ in rows) == doc["waves"][key]["prompt_tokens"],
            "batch coverage",
        )
        mma = "copy" in key
        _need(all((w == 298) == mma for w, _, _ in rows), "copy attribution")
        costs = {
            "prefill": (len(rows) * PER_GROUP, sum(d for _, d, _ in rows)),
            "decode": (n, ns),
        }
        waves[key] = {}
        for phase, (count, duration) in costs.items():
            ref = phases[phase]
            _need(
                0 < duration <= ref["families_ns"]["other"]
                and 0 < count < ref["kernels"],
                "phase totals",
            )
            waves[key][phase] = _cost(count, duration, ref["sum_ns"])
            totals[phase, "n"] += count
            totals[phase, "ns"] += duration
            totals[phase, "total"] += ref["sum_ns"]
            totals["kernels"] += ref["kernels"]
            symbol = MMA if mma and phase == "prefill" else VECTOR
            totals[symbol, "n"] += count
            totals[symbol, "ns"] += duration
    _need(totals["kernels"] == doc["kernels"] == 369399, "kernel coverage")
    summary = {
        p: _cost(totals[p, "n"], totals[p, "ns"], totals[p, "total"])
        for p in ("prefill", "decode")
    }
    combined = _cost(
        *(
            sum(r[field] for r in summary.values())
            for field in ("gdn_launches", "gdn_ns", "kernel_ns")
        )
    )
    return {
        "capture_sha256": CAPTURE,
        "projection_sha256": PIN,
        "public_sha256": prompt.PIN,
        "model": doc["model"],
        "hardware": doc["hardware"],
        "checked_responses": doc["checked_responses"],
        "events": totals["kernels"],
        "total": combined,
        "phases": summary,
        "symbols": {
            sym: {"launches": totals[sym, "n"], "ns": totals[sym, "ns"]}
            for sym in (VECTOR, MMA)
        },
        "waves": waves,
        "seeds": {str(seed): _compare(table, seed) for seed in doc["seeds"]},
        "scope": "Sum of archived device kernel durations. Prefill plus at most eight decode steps per wave. "
        "Native batch markers identify shapes. The grid alone cannot identify prompt lengths.",
        "limits": "The 55 comparison uses different prompts, and 26 also changes arrivals. "
        "The hypothetical gap keeps every other kernel cost fixed. No inference about scheduling feedback.",
        "g2": False,
        "launch_authorized": False,
        "serving_authorized": False,
        "causal_proof": False,
        "ttft_measured": False,
        "http_comparison": False,
        "performance_evidence": False,
    }


def analyze():
    """Recompute all fractions and bounds without accessing the raw event archive."""
    return _report(_DATA)


def verify_archive(path):
    """Rebuild the diagnostic directly from the pinned, unmodified CUPTI ZIP."""
    raw = generation_bundle._read(Path(path).absolute(), 4 << 20)
    _need(sha(raw) == CAPTURE, "archive digest")
    reference = profile_dream.analyze_20261221(raw)
    with ZipFile(BytesIO(raw)) as archive:
        table = {
            key: _project(json.loads(archive.read(f"{key}.json")))
            for key in reference["waves"]
        }
    return _report(table)
