"""Constrain CPU diagnoses to measured prompt geometry in the older A6000 archive."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from . import dream_delta_gpu as delta
from .dream_match import need


def shapes(wave):
    keys = ("prompt", "decode", "logits")
    observed = [tuple(b[k] for k in keys) for b in wave["batches"] if b["prompt"]]
    all_prompts = [
        tuple(b[k] for k in keys) for b in wave["full_shapes"] if b["prompt"]
    ]
    need(
        observed == all_prompts
        and wave["profiled"] == wave["reference"]
        and all(r["correct"] for r in wave["reference"])
        and len(wave["reference"]) == len(wave["lengths"]) > 0,
        "invalid prompt history",
    )
    lengths = Counter()
    for n, d, w in observed:
        need(n > 0 and d == 0 and w in (1, 2) and n % w == 0, "ambiguous batch")
        lengths[n // w] += w
    need(lengths == Counter(wave["lengths"]), "incompatible request lengths")
    return [[n, w] for n, _, w in observed]


def coverage(table):
    rows = {}
    total = Counter()
    for key, seq in table.items():
        name = key.split("-", 1)[1]
        rows[key] = {
            "calls": seq,
            "same_as_segmented": seq == [[52, 2], [29, 1]],
            "same_as_separate": seq == [[55, 1], [26, 1]],
            "copy_calls": seq.count([298, 2]),
        }
        if name in ("mixed16", "2+14", "7+9"):
            total.update(n // 2 for n, w in seq if w == 2)
    need(total, "no mixed observations")
    ordered = sorted(total, key=lambda n: (-n * total[n], n))
    return {
        "by_wave": rows,
        "mixed_groups": [[n, total[n], 2 * n * total[n]] for n in ordered],
        "priority_length": ordered[0],
        "priority_by": "observed_prompt_rows",
        "whole_segmented_sequence": sum(r["same_as_segmented"] for r in rows.values()),
        "archive": delta.CAPTURE,
        "post_hoc": True,
        "timing": False,
        "equivalent_arithmetic": False,
        "service_change": False,
        "g2": False,
    }


def archived(path):
    raw = delta.generation_bundle._read(path.absolute(), 4 << 20)
    record = delta.profile_dream.analyze_20261221(raw)
    table = {}
    with ZipFile(BytesIO(raw)) as z:
        for key in record["waves"]:
            wave = json.loads(z.read(key + ".json"))
            for batch in wave["batches"]:
                if batch["prompt"]:
                    delta._batch(batch, wave["symbols"])
            table[key] = shapes(wave)
    return coverage(table)
