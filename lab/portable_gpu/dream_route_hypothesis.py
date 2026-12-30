"""Compare four CPU routing blocks with frozen 35B kernel-duration contrasts.

The inputs identify CPU expert ranks only. The CUDA archive identifies launches
in event order, without expert IDs or a mapping from pointers to requests.
"""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_bridge_forecast as bridge
from .dream_match import need

PROTOCOL = "53ca9f65ee78300b1aa8843d34ad688e129c151621c8d9d896faf19cac6058f5"
PRIMARY = tuple((s, "tail2", n) for s in (44021, 44117) for n in (0, 1))
TRANSFER = tuple((s, "2+14", 0) for s in (44021, 44117))
COPIES = tuple((s, "copy2", n) for s, _, n in PRIMARY)
BLOCKS = 4


def _overlap(layers):
    need(type(layers) is list and len(layers) == BLOCKS, "four CPU blocks")
    shared, aligned = [], []
    for layer in layers:
        need(type(layer) is dict and "ids" in layer, "missing ranks")
        ids = layer["ids"]
        need(
            type(ids) is list
            and len(ids) == 2
            and all(
                type(row) is list
                and len(row) == 8
                and all(type(i) is int and 0 <= i < 256 for i in row)
                and len(set(row)) == 8
                for row in ids
            ),
            "invalid expert IDs",
        )
        left, right = ids
        shared.append(len(set(left).intersection(right)))
        aligned.append(sum(a == b for a, b in zip(left, right, strict=True)))
    return {"shared": shared, "same_rank": aligned}


def _index(samples):
    need(type(samples) is list and len(samples) == 10, "CPU coverage")
    result = {}
    for sample in samples:
        need(type(sample) is dict, "CPU sample")
        seed, wave, step = (sample.get(k) for k in ("seed", "wave", "step"))
        key = seed, wave, step
        need(
            type(seed) is int
            and type(wave) is str
            and type(step) is int
            and key in PRIMARY + TRANSFER + COPIES
            and key not in result,
            "duplicate or unregistered sample",
        )
        result[key] = _overlap(sample.get("layers"))
    return result


def _times(path):
    # V82 table verifies the entire device capture before extracting both
    # matched 55/26 steps. Recheck the transport pin on the second read.
    model, gpu = bridge.model, bridge.gpu
    primary = model.table(path)
    need(sha(encode(primary) + b"\n") == bridge.prior.GAPS, "changed V82 contrasts")
    data = gpu.archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(data) == gpu.archive.CAPTURE, "changed capture")
    rows = {key: primary[str(key[0])][key[2]] for key in PRIMARY}
    with ZipFile(BytesIO(data)) as archive:
        for key in TRANSFER:
            seed, wave, step = key
            group = json.loads(archive.read(f"{seed}-{wave}.json"))
            positions = [i for i, b in enumerate(group["batches"]) if b["decode"] == 2]
            # This is the first shared decode of the initial pair. The other
            # prompts have already been processed in the recorded CUDA run.
            need(positions == [11], "unexpected two-token positions")
            batch = group["batches"][positions[step]]
            need(batch["logits"] == 2 and not batch["prompt"], "decode geometry")
            target = [(group["symbols"][idx], ns) for _, ns, idx in batch["events"]]
            copy = gpu.stream(json.loads(archive.read(f"{seed}-copy2.json")), [298])[
                step
            ]
            need(bridge.chains([s for s, _ in target]) == 40, "transfer graph")
            rows[key] = model.rows(copy, target)
    return rows


def _contrast(inputs, key, observation):
    seed, wave, step = key
    base = inputs[seed, "copy2", step]
    target = inputs[key]
    # Opposite subtraction directions orient all three predictions positively.
    q4, q5 = (observation[k][:BLOCKS] for k in ("q4", "q5"))
    deltas = {
        "copy_shared_excess": sum(base["shared"]) - sum(target["shared"]),
        "q4_delta_ns": sum(q4),
        "q5_delta_ns": sum(q5),
    }
    failures = {k: "tie" if v == 0 else "negative" for k, v in deltas.items() if v <= 0}
    return {
        "seed": seed,
        "wave": wave,
        "step": step,
        "copy": base,
        "other": target,
        "q4_by_block_ns": q4,
        "q5_by_block_ns": q5,
        **deltas,
        "copy_same_rank_excess": sum(base["same_rank"]) - sum(target["same_rank"]),
        "failures": failures,
        "passed": not failures,
    }


def _next(failed):
    if "copy_shared_excess" in failed:
        return "hold_shared_count_fixed_and_permute_second_token_ranks"
    if failed:
        return "hold_routes_fixed_and_isolate_replay_variation_in_" + (
            "both_projections"
            if len(failed) == 2
            else min(failed).removesuffix("_delta_ns")
        )
    return "vary_shared_count_at_fixed_rank_alignment_and_weight_contents"


def evaluate(path: Path, samples: list):
    """Report each strict sign, keeping the transfer check separate."""
    inputs = _index(samples)
    times = _times(path)
    primary = [_contrast(inputs, key, times[key]) for key in PRIMARY]
    transfer = [_contrast(inputs, key, times[key]) for key in TRANSFER]
    failed = {k for row in primary + transfer for k in row["failures"]}
    return {
        "protocol": PROTOCOL,
        "capture": bridge.gpu.archive.CAPTURE,
        "source_gaps": bridge.prior.GAPS,
        "positions": list(range(BLOCKS)),
        "primary": primary,
        "transfer": transfer,
        "provisional_support": not failed,
        "next_counterexperiment": _next(failed),
        "diagnostic_only": True,
        "gpu_expert_ids_known": False,
        "causal_proof": False,
        "speed_prediction": False,
        "learning_promotion": False,
        "g2": False,
        "launch_authorized": False,
        "serving_authorized": False,
    }
