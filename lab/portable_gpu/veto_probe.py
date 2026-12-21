"""Re-plan an isolated CUDA experiment from a verified first-generation veto.

Client counts only nominate where to investigate. The row selector uses GPU
calibration rows, independent of the client count of any future request.
No worker, serving configuration or generation journal is changed.
"""
from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

from ironmule import experience, reduce_codegen, reduction_policy
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    generation_history,
    paired_watch,
    verify_generations,
    width_probe,
)


def _check(condition):
    if not condition:
        raise ValueError("expected an open, verified, unpromoted A6000 veto history")


def _targets(diagnosis):
    return sorted(w for w in reduction_policy.WIDTHS if any(
        item["load"] == str(w) and item["metric"] == "ttft_p50_ms" and item["loss_at_least"] > 0
        for item in diagnosis["repeated_losses"]
    ))


def _decide(grids, trials, targets):
    """Require agreement with every local calibration and the fitted cost model."""
    ref = reduce_codegen.DEFAULT
    model = reduction_policy.next_trial(grids, trials, None)
    shape = model["shape"]
    _check(shape is not None and tuple(shape) != ref and shape not in [t["shape"] for t in trials])
    _check(all(model["replay"][reduction_policy._arm(t["shape"])]["failures"] == 1 for t in trials))
    measurements = [reduction_policy._grid(g) for g in grids]
    rows = []
    for width in targets:
        features = reduction_policy._features(*shape, width)
        baseline = reduction_policy._features(*ref, width)
        delta = math.fsum(w * (x - y) for w, x, y in zip(model["weights"], features, baseline, strict=True))
        ratios = [g[(*shape, width)] / g[(*ref, width)] for g in measurements]
        prediction = math.exp(delta)
        rows.append({"rows": width, "calibration_ratios": ratios, "fitted_ratio": prediction,
                     "selected": max(*ratios, prediction) < .98})
    return model, rows


def _sources(shape, widths):
    if not widths:
        return {}
    return {role: width_probe._unit(shape, mask, reference=reduce_codegen.DEFAULT)
            for role, mask in (("control", []), ("candidate", widths))}


def propose(bundle: Path, digest: str):
    """Use only the last committed contiguous journal, in a temporary private store."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "study"
        proof = generation_bundle.unpack(bundle, root, digest)
        status = generation_bundle._json(root / "status.json")
        _check(proof["reported_winner"] is None and proof["promotions"] == 0
               and status["active"] is None and status["progress"]["state"] == "open"
               and status["progress"]["blocked"] is False
               and all(t["status"] == "veto" and t["parent"] is None for t in proof["trials"]))
        folders = generation_bundle._folders(root)
        scope = generation_bundle._json(folders[-1] / "scope.json")
        _check(generation_history._bound(scope) and scope["hardware"]["cc"] == "8.6" and scope["hardware"]["gpu"] == "NVIDIA RTX A6000"
               and scope["gguf_sha256"] == paired_watch.MODEL_SHA256)
        memory = experience.Memory(Path(work) / "replay")
        count = memory.import_file(folders[-1] / "experience.zip")
        _check(count > 0 and memory.verify()["entries"] == count)
        events = {entry["id"]: entry["payload"] for entry in memory.entries() if entry["imported"]}
        grids, trials, targets = [], [], set()
        for folder, trial in zip(folders, proof["trials"], strict=True):
            item = events[trial["event"]]
            _check(item["status"] == "veto" and item["passed"] is False and "strategy" not in item)
            decision = events[item["proposal"]]
            grids.append(events[decision["calibration"]]["timings"])
            trials.append(item)
            verdict = generation_bundle._json(folder / "verdict.json")
            targets.update(_targets(verify_generations._explain(verdict, decision)))
        model, rows = _decide(grids, trials, sorted(targets))
        widths = [item["rows"] for item in rows if item["selected"]]
        sources = _sources(model["shape"], widths)
        info = {
            "protocol": "veto-probe.v1", "bundle_sha256": digest, "hardware": scope["hardware"],
            "gguf_sha256": scope["gguf_sha256"], "parent": None, "control": list(reduce_codegen.DEFAULT),
            "events": [t["event"] for t in proof["trials"]], "rejected": [t["shape"] for t in trials],
            "minimum_gain": status["learning"]["minimum_gain"], "training_rows": model["training_rows"],
            "model_sha256": sha(encode(model)), "shape": model["shape"], "cells": rows, "widths": widths,
            "sources": {name: sha(raw) for name, raw in sources.items()},
            "gpu_executed": False, "performance_evidence": False, "serving_authorized": False,
        }
        return info, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--system-headers", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info, sources = propose(args.archive, args.digest)
    if sources:
        width_probe._compile(sources, args.nvcc, args.system_headers)
    info["compiled_target"] = "sm_86" if sources else None
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in sources.items():
        (args.output / (name + ".cu")).write_bytes(raw)
    (args.output / "proposal.json").write_bytes(encode(info) + b"\n")
    print(encode(info).decode())


if __name__ == "__main__":
    main()
