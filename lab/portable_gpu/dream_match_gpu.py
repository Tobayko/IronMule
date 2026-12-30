"""Align two-token decode launches from the original A6000 CUPTI capture."""

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_delta_gpu as archive
from .dream_match import need

SHAPES = {"q4": ("12, 2, true", 256), "q5": ("13, 2, false", 1024)}


def stream(wave, rows):
    pre = [b["prompt"] for b in wave["batches"] if b["prompt"]]
    need(pre == rows, "wrong prompt regime")
    steps = []
    for b in wave["batches"][len(pre) :]:
        if b["decode"] != 2:
            break
        need(b["prompt"] == 0 and b["logits"] == 2, "wrong step geometry")
        steps.append([(wave["symbols"][idx], ns) for _, ns, idx in b["events"]])
    return steps


def group(symbol):
    name, grid, block = symbol
    if name.startswith("void mul_mat_vec_q_moe<"):
        for tag, (params, width) in SHAPES.items():
            if name.startswith(f"void mul_mat_vec_q_moe<(ggml_type){params}>("):
                need(grid == [width, 8, 1] and block == [32, 2, 1], "expert geometry")
                return tag
        raise ValueError("unrecognized expert")
    return "dense" if name.startswith("void mul_mat_vec_q<") else "other"


def align(base, mixed):
    need(len(base) == len(mixed) == 1757, "launch count")
    visits = Counter()
    left, right = Counter(), Counter()
    for (x, a), (y, b) in zip(base, mixed, strict=True):
        need(x == y and type(a) is type(b) is int and min(a, b) > 0, "launch match")
        k = group(x)
        visits[k] += 1
        left[k] += a
        right[k] += b
    need(visits["q4"] == visits["q5"] == 40 and visits["dense"] > 0, "expert counts")
    return {
        "signature": sha(encode([x for x, _ in base])),
        "counts": dict(visits),
        "copy_ns": dict(left),
        "tail_ns": dict(right),
        "delta_ns": {k: right[k] - left[k] for k in visits},
        "total_delta_ns": right.total() - left.total(),
    }


def project(path):
    archive.verify_archive(path)
    blob = archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(blob) == archive.CAPTURE, "capture changed")
    records = []
    with ZipFile(BytesIO(blob)) as z:
        for seed in (44021, 44117):
            base = stream(json.loads(z.read(f"{seed}-copy2.json")), [298])
            mixed = stream(json.loads(z.read(f"{seed}-tail2.json")), [55, 26])
            need(len(base) == 8 and len(mixed) == 2, "paired prefix")
            for step, pair in enumerate(zip(base[:2], mixed, strict=True), start=1):
                records.append({"seed": seed, "step": step, **align(*pair)})
    return {"source": archive.CAPTURE, "pairs": records}


def nominate(report):
    pairs = report["pairs"]
    need(
        [(r["seed"], r["step"]) for r in pairs]
        == [(s, n) for s in (44021, 44117) for n in (1, 2)]
        and report["source"] == archive.CAPTURE,
        "profile coverage",
    )
    # Require the same positive leader among specific kernels on both
    # steps and seeds. A cross-workload association is only a target.
    ranks = [{k: v for k, v in r["delta_ns"].items() if k != "other"} for r in pairs]
    winners = [
        k
        for k in SHAPES
        if all(d[k] > max(0, *(v for t, v in d.items() if t != k)) for d in ranks)
    ]
    return (
        winners[0]
        if len(winners) == 1 and all(r["total_delta_ns"] > 0 for r in pairs)
        else None
    )
