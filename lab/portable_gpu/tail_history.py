"""Learn where to probe first-token tails from a pinned, vetoed FIFO trial.

The split is the direct probe's prefix, not a reconstruction of HTTP arrivals.
No measured rates, strategy, worker identity or serving rights leave this reader.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import arrival_policy, load_memory, mixed_policy, wave_policy
from ironmule._experience_store import encode, sha

from . import generation_bundle, join_history, load_advice, paired_35b, paired_watch


def _require(ok):
    if not ok:
        raise ValueError("unbound tail evidence")


def _orders(replayed, recorded):
    """Bind all six loads in both orders to the watcher's raw request replay."""
    gains = []
    for row, timing, order, seed in zip(replayed, recorded, paired_watch.ORDERS, paired_35b.SEEDS, strict=True):
        _require(row["order"] == ",".join(order) and timing["order"] == list(order)
                 and row["seed"] == timing["seed"] == seed)
        measured = {}
        for name in order:
            arm = "candidate" if name == "B" else name
            measured[name] = {width: {metric: values[arm] for metric, values in panel.items()}
                              for width, panel in row["performance"].items()}
            measured[name]["quality"] = row["quality"][name]
        _require(encode(measured) == encode(timing["per_load"]))
        # Recompute signs against the stronger control separately for each
        # metric. A fast aggregate must not hide a regression at one width.
        gains.append({k: load_memory._gains(timing, k) for k in (*load_memory.LOADS, "aggregate")})
    return gains


def _fit(gains, floor):
    """A repeatable mixed tail and a four-way tail despite preserved capacity."""
    _require(len(gains) == 2 and type(floor) in (float, int) and .02 <= floor < 1)
    mixed = four = 0
    for row in gains:
        if (row["aggregate"]["output_tps"] <= floor or row["quality"]["ttft_p50_ms"] <= 0
                or any(row[k][metric] <= 0 for k in (*load_memory.LOADS, "aggregate")
                       for metric in load_memory.CAPACITY)):
            return None
        mixed += row["quality"]["ttft_p95_ms"] < 0
        four += row["4"]["ttft_p95_ms"] < 0
    if mixed != 2 or not four:
        return None
    return {"mixed_orders": mixed, "four_orders": four}


def _replay(folder, study):
    """Check all predecessors, but only the last attempt can supply the lesson."""
    previous, history, tried = {}, [], []
    for i, trial in enumerate(study["trials"]):
        name = load_advice._BUNDLES[i]
        archive = load_advice._receipt(folder / name, study["transfers"][name], previous, trial)
        raw = study["raw_recalculation"][i]
        for expected, entry in zip(history, archive["watch_history"], strict=True):
            _require(encode({k: entry[k] for k in expected}) == encode(expected))
        if i:
            attempt = study["attempts"][i-1]
            _require(encode(archive["screen"]["tried"]) == encode(tried) and trial["strategy"] not in tried
                     and attempt["probes"] == len(archive["screen"]["rows"])
                     and encode(attempt["numeric_arms"]) == encode(archive["mmvq_test"]["arms"]))
            tried.append(trial["strategy"])
        # This regrades every answer, recomputes timings, checks control
        # identities and runs the original dispatch, layout and numeric gates.
        verdict = paired_watch.judge(archive)
        _require(verdict["status"] == trial["status"] and verdict["passed"] is raw["qualified"]
                 and verdict["reasons"] == raw["reasons"] == trial["diagnosis"]["reasons"]
                 and verdict["learning"]["minimum_gain"] == trial["minimum_gain"])
        upper = max(arm[where]["gate"]["interval"][1] for period in archive["rounds"]
                    for arm in period["arms"] for where in ("before", "after"))
        _require(upper == raw["max_perplexity_ratio_upper"])
        gains = _orders(verdict["rounds"], raw["orders"])
        entry = dict(verdict["observation"], status=trial["status"], active=trial["active"],
                     champion=trial["parent"] or "origin", shape=trial["shape"])
        if i:
            entry["strategy"] = sha(encode(trial["strategy"]))
            for j, period in enumerate(archive["rounds"]):
                events = load_advice._events(period, archive["scope"], j)
                held = [e for e in events if e.get("partial") is not None]
                panel = raw["orders"][j]["arrivals"]["B"]["quality"]
                _require(encode([held, []]) == encode(panel["partial_events_by_wave"]))
        history.append(entry)
    if not any(o["arrivals"]["B"]["quality"]["partial_count"] for o in raw["orders"]):
        return None
    _require(raw["throughput_floor"] == study["g2_throughput_floor"] == .02)
    return _fit(gains, max(raw["throughput_floor"], verdict["learning"]["minimum_gain"]))


def _derive(path, digest):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None)
    study = json.loads(raw)
    trials = study["trials"]
    runtime = study["scope"]["runtime"]
    if (runtime.get("partial_dispatch") != arrival_policy.PARTIAL or "tail_dispatch" in runtime
            or runtime.get("mixed_policy") != mixed_policy.VERSION
            or len(trials) != len(load_advice._BUNDLES) or any(t["status"] != "veto" for t in trials[1:])):
        return None
    split = runtime["stagger_prefix"]
    prior = runtime["partial_advice"]["source"]
    _require(digest not in (prior, runtime["stagger_feedback"]["source"])
             and encode(study["strategy"]) == encode(trials[-1]["strategy"])
             and encode(study["numeric_arms"]) == encode(study["attempts"][-1]["numeric_arms"]))
    if not arrival_policy.partial_threshold(study["scope"], trials[-1]["strategy"]):
        return None
    # Bind cumulative archives, FIFO side reports, direct trials and restart
    # to the same digest. Never execute files from the evidence directory.
    load_advice._observations(path.parent, study)
    join_history._check_panels(path.parent, study, split)
    counts = _replay(path.parent, study)
    if counts is None:
        return None
    advice = dict(counts, split=split, source=digest)
    wave_policy.check_tail_advice(advice, split, prior)
    return advice


def derive(path, digest):
    """Return a compact probe suggestion, or None for an ineligible study."""
    try:
        return _derive(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid tail receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256)).decode())


if __name__ == "__main__":
    main()
