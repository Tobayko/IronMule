"""Attribute mixed HTTP wall time to the 16- and 2-request waves after a pinned replay.

The split describes the initial FIFO dispatch on B. The controls may dispatch
differently. Keep both controls and both orders. These diagnostics do not
estimate a causal effect, select a worker or authorize a promotion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule import load_memory
from ironmule._experience_store import encode

from . import generation_bundle, load_advice, paired_35b


def _check(condition):
    if not condition:
        raise ValueError("unverified split outcome")


def _compare(groups, ends, tokens):
    _check(set(ends) == set(tokens) == {"A", "B", "AA"})
    for key in ends:
        _check(len(ends[key]) == len(tokens[key]) == 2)
        _check(all(type(v) in (int, float) and 0 < v < float("inf") for v in ends[key]))
        _check(all(type(n) is int and n > 0 for n in tokens[key]))
        _check(tokens[key] == tokens["A"])
    _check(groups and sum(a + b for a, b in groups) == 16
           and all(type(a) is type(b) is int and a > 0 and b >= 0 for a, b in groups))
    # Never invent a pooled arm by taking one wave each from A and AA.
    ref = min(("A", "AA"), key=lambda k: sum(ends[k]))
    pattern = "multiple" if len(groups) > 1 else "partial" if groups[0][1] else "full"
    return {
        "dispatch": pattern, "groups": groups, "wave_ms": ends,
        "wave_delta_ms": [value - min(ends["A"][i], ends["AA"][i]) for i, value in enumerate(ends["B"])],
        "pooled_reference": ref,
        "pooled_output_gain": sum(ends[ref]) / sum(ends["B"]) - 1,
    }


def _outcome(period, timing, groups):
    ends, tokens = {}, {}
    _check([a["name"] for a in period["arms"]] == timing["order"])
    for arm in period["arms"]:
        name, result = arm["name"], arm["result"]
        _check(name not in ends and result["seed"] == timing["seed"])
        paired_35b.replay(result)
        waves = result["quality_waves"]
        _check([wave["width"] for wave in waves] == [16, 2])
        metrics = paired_35b._metrics(waves)
        _check(metrics.pop("accuracy") == 1 and encode(metrics) == encode(timing["per_load"][name]["quality"]))
        ends[name] = [max(row["latency_ms"] for row in wave["requests"]) for wave in waves]
        tokens[name] = [sum(row["completion_tokens"] for row in wave["requests"]) for wave in waves]
    row = _compare(groups, ends, tokens)
    _check(abs(row["pooled_output_gain"] - timing["relative_gains"]["quality"]["output_tps"]) < 1e-10)
    return row


def derive(path, digest):
    """Use only the original receipts and recomputed per-order measurements."""
    path = Path(path)
    raw = generation_bundle._read(path)
    load_memory.extract(raw, expected_sha256=digest)
    study = json.loads(raw)
    observations = load_advice._observations(path.parent, study)
    load_memory.fit_stagger(observations)
    previous, outcomes = {}, []
    for i, trial in enumerate(study["trials"]):
        name = load_advice._BUNDLES[i]
        archive = load_advice._receipt(path.parent / name, study["transfers"][name], previous, trial)
        if not i:
            continue
        timings = study["raw_recalculation"][i]["orders"]
        for order, (period, timing, groups) in enumerate(
            zip(archive["rounds"], timings, observations[i - 1], strict=True), 1
        ):
            row = _outcome(period, timing, groups)
            outcomes.append(dict(attempt=i, order=order, **row))
    return {"measurement_sha256": digest, "serving_authorized": False, "diagnostic_only": True, "orders": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.measurement, args.sha256), indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
