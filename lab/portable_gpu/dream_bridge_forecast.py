"""One-device stress test of frozen V82 forecasts within larger decode batches."""

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_expert_transfer as prior
from .dream_match import need

model, gpu = prior.model, prior.gpu
PROTOCOL = "e25c8ef0524f2fd3a7a6eb533dc26a4cdd9258f3e670f9200447519031acba7a"
# (seed, wave, native batch, launch offset), all indices zero based.
SLICES = (
    (44021, "mixed16", 11, 1558),
    (44021, "2+14", 13, 0),
    (44021, "2+14", 13, 1757),
    (44021, "7+9", 14, 3315),
    (44021, "7+9", 15, 0),
    (44021, "7+9", 16, 0),
    (44117, "7+9", 15, 0),
    (44117, "7+9", 16, 0),
)
Q4 = "void mul_mat_vec_q_moe<(ggml_type)12, 2, true>("
Q5 = "void mul_mat_vec_q_moe<(ggml_type)13, 2, false>("
CHAIN = (
    ("void topk_moe_cuda<256, false>(", [1, 1, 1], [32, 8, 1]),
    ("quantize_q8_1(", [8, 1, 2], [256, 1, 1]),
    (Q4, [256, 8, 1], [32, 2, 1]),
    ("quantize_q8_1(", [2, 8, 2], [256, 1, 1]),
    (Q5, [1024, 8, 1], [32, 2, 1]),
    ("moe_weighted_reduction_f32(", [2, 8, 1], [256, 1, 1]),
)


def chains(symbols):
    """Check adjacency in event order, not elapsed times or routing identity."""
    down = []
    paired = []
    for i, (name, _, block) in enumerate(symbols):
        if block != [32, 2, 1]:
            continue
        if name.startswith(Q5):
            down.append(i)
        if name.startswith(Q4):
            need(i >= 2 and i + 3 < len(symbols), "partial expert chain")
            for (s, grid, threads), (prefix, g, t) in zip(
                symbols[i - 2 : i + 4], CHAIN, strict=True
            ):
                need(
                    s.startswith(prefix) and grid == g and threads == t, "expert chain"
                )
            paired.append(i + 2)
    need(paired == down, "unpaired down projection")
    return len(paired)


def inventory(raw, signature):
    """Find every exact launch subsequence, never selecting by measured duration."""
    counts = Counter()
    found = {}
    copies = {}
    with ZipFile(BytesIO(raw)) as archive:
        for seed in model.SEEDS:
            wave = json.loads(archive.read(f"{seed}-copy2.json"))
            steps = gpu.stream(wave, [298])
            need(len(steps) == 8, "copy coverage")
            copies[seed, "copy2", 3, 0] = steps[2]
        reference = [s for s, _ in next(iter(copies.values()))]
        need(len(reference) == 1757 and sha(encode(reference)) == signature, "graph")
        for file in archive.namelist():
            if file == "scope.json":
                continue
            seed, wave = file.removesuffix(".json").split("-", 1)
            doc = json.loads(archive.read(file))
            for n, b in enumerate(doc["batches"]):
                symbols = [doc["symbols"][idx] for _, _, idx in b["events"]]
                if b["prompt"]:
                    counts["prompt"] += chains(symbols)
                    continue
                if b["decode"] <= 2:
                    counts["decode_le_2"] += chains(symbols)
                    continue
                counts["larger"] += chains(symbols)
                end = 0
                for i, first in enumerate(symbols):
                    if (
                        first != reference[0]
                        or symbols[i : i + len(reference)] != reference
                    ):
                        continue
                    key = (int(seed), wave, n, i)
                    need(key not in found and i >= end, "repeated or overlapping slice")
                    end = i + len(reference)
                    found[key] = [
                        (doc["symbols"][idx], ns) for _, ns, idx in b["events"][i:end]
                    ]
    need(counts == {"prompt": 36, "decode_le_2": 880, "larger": 320}, "chain counts")
    need(set(found) == set(SLICES) and counts["larger"] == 40 * len(found), "inventory")
    return {**copies, **found}, dict(counts)


def evaluate(path: Path):
    # table() independently verifies the ZIP and recreates the source contrasts.
    samples = model.table(path)
    need(
        sha(encode(samples) + b"\n") == prior.GAPS
        and sha(encode(model.evaluate(samples)) + b"\n") == prior.FORECAST,
        "changed V82 evidence",
    )
    raw = gpu.archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(raw) == gpu.archive.CAPTURE, "archive changed")
    signature = samples["44021"][0]["signature"]
    data, counts = inventory(raw, signature)

    def contrast(base, target):
        need(base[0] == target[0] and base != target, "invalid target")
        (source,) = [s for s in model.SEEDS if s != target[0]]
        observation = model.rows(data[base], data[target])
        # V82 compares exact rational MAEs before converting them for display.
        score = prior.check(samples[str(source)], observation)
        need(len(score["mae_ns"]) == 14, "missing competitor")
        return {
            "source_seed": source,
            "base": list(base),
            "target": list(target),
            "observation": sha(encode(observation)),
            **score,
        }

    groups = {
        "staggered": [
            contrast((s, "7+9", 15, 0), (s, "7+9", 16, 0)) for s in model.SEEDS
        ],
        "same_batch": [contrast((44021, "2+14", 13, 0), (44021, "2+14", 13, 1757))],
        "sensitivity": [contrast((key[0], "copy2", 3, 0), key) for key in SLICES],
    }
    failed = [k for k, cases in groups.items() if not all(c["passed"] for c in cases)]
    return {
        "protocol": PROTOCOL,
        "capture": gpu.archive.CAPTURE,
        "source_gaps": prior.GAPS,
        "source_forecast": prior.FORECAST,
        "signature": signature,
        "slices": [list(k) for k in SLICES],
        "chain_counts": counts,
        "groups": groups,
        "failed_groups": failed,
        "all_contrasts": not failed,
        "lesson": "retain_original_scope"
        if failed
        else "support_on_archived_slices_only",
        "independent_devices": 1,
        "prospective": False,
        "causal_proof": False,
        "routing_known": False,
        "learning_promotion": False,
        "performance_evidence": False,
        "g2": False,
        "serving_authorized": False,
        "launch_authorized": False,
    }
