"""Cross-check an operator priority on the archived device, never a service claim."""

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_carry109_memory as parent
from . import dream_coupled_gpu as gpu

need = gpu.need
SPECIALIZATIONS = {
    "q4_matrix": (
        "void mul_mat_q<(ggml_type)12, 8, false, (ggml_prec)30, true, false>(",
        [366, 8, 1],
    ),
    "q5_matrix": (
        "void mul_mat_q<(ggml_type)13, 8, false, (ggml_prec)30, false, false>(",
        [5856, 1, 1],
    ),
}


def marker(batch, symbols):
    need(
        batch["prompt"] == 110 and batch["logits"] == 2 and not batch["decode"],
        "unmatched marker",
    )
    labels = [gpu.family(s[0]) for s in symbols]
    events = batch["events"]
    clocks = gpu.sweep(batch["span_ns"], events, labels)
    matched = Counter()
    for _start, _length, index in events:
        k = labels[index]
        if k not in SPECIALIZATIONS:
            continue
        name, grid, block = symbols[index]
        prefix, shape = SPECIALIZATIONS[k]
        need(
            name.startswith(prefix) and grid == shape and block == [32, 8, 1],
            "changed MMQ",
        )
        matched[k] += 1
    need(matched == {"q4_matrix": 39, "q5_matrix": 39}, "partial MMQ capture")
    return {
        "span_ns": clocks["span_ns"],
        "q4_ns": clocks["q4_matrix_only_ns"],
        "q5_ns": clocks["q5_matrix_only_ns"],
        "cross_family_ns": clocks["cross_family_ns"],
        "uncovered_ns": clocks["uncovered_ns"],
    }


def report(path, lesson):
    need(
        sha(encode(lesson))
        == "3304073ada4232432c5b8c926d2f130d0ce6ab514b8de64544605bdf8ae6a879"
        and lesson["exposure"]["next_family"] == "MUL_MAT_ID/q4_K",
        "changed CPU observation",
    )
    raw = gpu.capture.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(raw) == gpu.capture.CAPTURE, "foreign device capture")
    records = gpu.extract(path)
    need(records["source"] == sha(raw), "foreign timestamps")
    rows = []
    with ZipFile(BytesIO(raw)) as z:
        for key, group in records["groups"].items():
            data = json.loads(z.read(key + ".json"))
            for ordinal, (b, ref) in enumerate(
                zip(data["batches"], group, strict=True)
            ):
                if b["prompt"] != 110:
                    continue
                actual = marker(b, data["symbols"])
                need(
                    ref["phase"] == "prefill"
                    and all(
                        actual[k] == ref[k]
                        for k in ("span_ns", "uncovered_ns", "cross_family_ns")
                    ),
                    "scope mismatch",
                )
                rows.append({"wave": key, "ordinal": ordinal, **actual})
    need(
        Counter(r["wave"] for r in rows)
        == {f"{s}-{w}": 2 for s in (44021, 44117) for w in ("7+9", "2+14", "mixed16")},
        "missing holdout",
    )
    by_group = {}
    for kind in ("mixed16", "7+9", "2+14", "all"):
        sub = [r for r in rows if kind == "all" or r["wave"].endswith("-" + kind)]
        by_group[kind] = {
            k: sum(r[k] for r in sub)
            for k in ("q4_ns", "q5_ns", "span_ns", "cross_family_ns", "uncovered_ns")
        }
        by_group[kind].update(
            calls=len(sub), q4_above_q5=sum(r["q4_ns"] > r["q5_ns"] for r in sub)
        )
    return {
        "source": records["source"],
        "rows": rows,
        "groups": by_group,
        "hardware": "RTX A6000",
        "attribution": "exclusive MMQ family clocks only",
        "matched_tensor": False,
        "service_gain": None,
        "transfer": None,
        "cause_confirmed": False,
        **parent.p.plan.DENY,
    }
