"""Evaluate a new descriptor order on archived 35B maps, without CUDA timing."""

from __future__ import annotations

import json
from pathlib import Path

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_prompt_gpu as profile
from . import dream_tilings158 as routes
from .dream_match import need

INPUTS = {
    "input478.json": "c4683667ae08068e0cf8d6fa95896b927c4632d52502321847c5ce8f30d705a7",
    "maps571.json": "91ce496b89a2ab54eaee3bed7fbe5ad9c04bc08dff8f757c8bb91a01012cc93e",
    "routes158.json": routes.LABELS,
}
COUNTS = {"old_pairs": 24, "old_short": 24, "old_long": 24, "ordinary": 150,
          "identical": 9, "train": 117, "holdout": 117}
DENY = {"gpu_timing": False, "causal": False, "adopt": False, "g2": False,
        "launch_authorized": False, "serving_authorized": False}


def collect(folder):
    """Retain only anonymous routing histograms and the old J16 labels."""
    def read(name):
        file = Path(folder) / name
        need(file.is_file() and not file.is_symlink() and file.stat().st_size <= 1 << 20, "map size")
        raw = file.read_bytes()
        need(sha(raw) == INPUTS[name], "foreign maps")
        return raw

    old = json.loads(read("input478.json"))["observations"]
    maps = json.loads(read("maps571.json"))
    groups = {k: [] for k in COUNTS}
    for case in old:
        kind = {("discovery", 8, 55): "old_pairs", ("check", 8, 26): "old_short",
                ("check", 16, 149): "old_long"}.get((case["split"], case["width"], case["lengths"][0]))
        need(kind and case["lengths"] == [case["lengths"][0]] * 2 and
             all(sum(row) == sum(case["lengths"]) * 8 for row in case["layers"]), "prior maps")
        groups[kind].extend(case["layers"])
    for i, example in enumerate(maps):
        for block in example["blocks"]:
            groups["identical" if i >= 21 else "ordinary"].extend(block)
    for k, _, labels in routes.layers(read("routes158.json")):
        groups[k].append(labels)
    return groups


def assignments(groups):
    """One feasible completion per J16 label map, never the missing original counts."""
    need(type(groups) is dict and {k: len(v) for k, v in groups.items()} == COUNTS, "layer census")
    for group in COUNTS:
        long = group in ("train", "holdout")
        for data in groups[group]:
            if long:
                counts = routes.old_counts(data)
                routes.check(counts, data)
                yield group, 16, 298, tuple(counts), tuple(data)
            else:
                counts = tuple(data)
                n = expert_tiles.size(counts)
                width = 16 if group == "old_long" else 8
                need(n == 298 if width == 16 else 2 <= n <= 256, "width eligibility")
                stock = cache.slots(counts, width)
                labels = tuple(e if low < high else None for e, low, high in stock)
                need(tuple(routes.map_counts(counts, width)) == labels, "stock assignment")
                yield group, width, n, counts, labels


def cases(groups):
    return "".join(f"{j} " + " ".join(map(str, counts)) + "\n"
                   for _, j, _, counts, _ in assignments(groups)).encode()


def exposure():
    raw = profile.DATA.read_bytes()
    need(sha(raw) == profile.PIN, "profile")
    out = {}
    for key, wave in json.loads(raw)["waves"].items():
        phase = wave["phases"]["prefill"]
        leader = phase["leader"]
        if not leader.startswith("void mul_mat_q<(ggml_type)12, "):
            continue
        out[key] = {"all_kernel_ns": phase["sum_ns"], "mmq_ns": phase["families_ns"]["MMQ"],
                    "leader_ns": phase["leader_ns"], "leader": leader,
                    "half_leader_saved_fraction": phase["leader_ns"] / (2 * phase["sum_ns"])}
    need(len(out) > 0, "no profiled leader")
    return out


def evaluate(groups):
    rows = {key: [] for key in groups}
    charges = []
    for group, width, n, counts, labels in assignments(groups):
        # The transformed order is fixed by labels, even if a J16 interval
        # can have many valid lengths. An independent completion must agree.
        witness = sorted(cache.slots(counts, width))
        joined = tuple(e if low != high else None for e, low, high in witness)
        need(cache.adjacent(labels, width, n) == joined, "unreachable permutation")
        rows[group].append(cache.compare(labels, width, n))
        charges.append([group, n, width, sha(encode(labels)), sha(encode(joined))])
    reports = {key: cache.summarize(values) for key, values in rows.items()}
    discovery = all(reports[k]["primary_improved"] for k in ("old_pairs", "train"))
    evaluation = all(reports[k]["primary_improved"] for k in ("old_short", "old_long", "ordinary", "holdout"))
    review = any(record["regressions"] for record in reports.values())
    return {
        "schema": "expert-order/1", "inputs": INPUTS, "maps": sha(encode(groups)),
        "pairs": sha(encode(charges)), "scenarios": reports, "slab_bytes": cache.SLAB_BYTES,
        "profile": profile.PIN, "exposure": exposure(), "simulated": True,
        "discovery": discovery, "evaluation": evaluation, "schedule_risk": review,
        "next": "review_issue_order" if review else "inspect_device_counters" if discovery and evaluation else "pause",
        "latency_prediction": None, "control": "same tile count and matrix work", **DENY,
    }
