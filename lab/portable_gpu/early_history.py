"""Suggest one pre-reader experiment from independently replayed tail trials.

An interval between sending the batch and starting the reader is an opportunity
to test. It is not a measured saving, a causal attribution or serving authority.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import arrival_policy, load_memory, mixed_policy, wave_policy
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    join_history,
    load_advice,
    paired_35b,
    paired_watch,
    tail_history,
)


def _require(ok):
    if not ok:
        raise ValueError("unbound early-stream evidence")


def _fit(attempts):
    """Count orders, never individual joiners. Keep both wins and losses."""
    _require(len(attempts) == 3)
    held, adverse, four = 0, 0, 0
    plans, affected, orders = set(), set(), set()
    for plan, gains, events in attempts:
        key = encode(plan)
        _require(key not in plans and len(gains) == len(events) == 2)
        plans.add(key)
        for index, (row, group) in enumerate(zip(gains, events, strict=True)):
            narrow, mixed = (row[load]["ttft_p95_ms"] for load in ("4", "quality"))
            _require(all(type(x) in (float, int) and math.isfinite(x) for x in (narrow, mixed)))
            four += narrow > 0
            if not group:
                continue
            if len(group) != 1:
                return None
            dispatch = group[0]["dispatch"]
            sent, ready = dispatch["sent_us"], dispatch["ready_us"]
            _require(type(sent) is type(ready) is int and 0 <= sent <= ready < 2**53)
            if sent == ready:
                return None
            held += 1
            if mixed < 0:
                adverse += 1
                affected.add(key)
                orders.add(index)
    if four != 6 or held < 4 or len(affected) < 2 or orders != {0, 1}:
        return None
    return {"dispatch": wave_policy.EARLY, "held_orders": held,
            "adverse_held_orders": adverse, "improved_four_orders": four}


def _verdict(archive, trial, raw, history):
    """Reconstruct the watcher's decisions, including its changing gain guard."""
    for expected, entry in zip(history, archive["watch_history"], strict=True):
        _require(encode({k: entry[k] for k in expected}) == encode(expected))
    result = paired_watch.judge(archive)
    _require(result["status"] == trial["status"] and result["passed"] is raw["qualified"]
             and result["reasons"] == raw["reasons"] == trial["diagnosis"]["reasons"])
    learned = result["learning"]["minimum_gain"]
    _require(type(learned) in (float, int) and .01 <= learned < 1 and learned == trial["minimum_gain"])
    floors = {"output_tps": max(.02, learned), "ttft_p50_ms": .01} if history else {"output_tps": .01}
    _require(encode(floors) == encode(trial["diagnosis"]["strict_gain_floors"])
             and raw["throughput_floor"] == floors["output_tps"])
    upper = max(arm[where]["gate"]["interval"][1] for period in archive["rounds"]
                for arm in period["arms"] for where in ("before", "after"))
    _require(upper == raw["max_perplexity_ratio_upper"])
    observation = dict(result["observation"], status=trial["status"], active=trial["active"],
                       champion=trial["parent"] or "origin", shape=trial["shape"])
    if history:
        observation["strategy"] = sha(encode(trial["strategy"]))
    history.append(observation)
    return tail_history._orders(result["rounds"], raw["orders"])


def _held(archive, orders):
    """Only B's newly observed, matched suffix in the wide factual wave counts."""
    scope = archive["scope"]
    threshold = arrival_policy.partial_threshold(scope, scope["strategy"])
    _require(threshold > 0)
    groups = []
    for index, (period, row) in enumerate(zip(archive["rounds"], orders, strict=True)):
        # _events checks the original bounded trace, including gap order,
        # initial consumers, the drain, and actual matched FIFO joiners.
        events = load_advice._events(period, scope, index)
        held = [e for e in events if e["partial"] is not None]
        panel = row["arrivals"]["B"]["quality"]
        _require(encode([held, []]) == encode(panel["partial_events_by_wave"])
                 and len(held) == panel["partial_count"] and panel["partial_enabled"] is True)
        for event in held:
            marker = event["partial"]
            _require(marker["max_tokens"] == paired_35b.MAX_TOKENS
                     and 0 < marker["matched"] == marker["width"] - event["depth"] <= event["streamed"])
        groups.append(held)
    return groups


def _replay(folder, study):
    previous, history, attempts = {}, [], []
    runtime = study["scope"]["runtime"]
    for i, trial in enumerate(study["trials"]):
        name = load_advice._BUNDLES[i]
        archive = load_advice._receipt(folder / name, study["transfers"][name], previous, trial)
        raw = study["raw_recalculation"][i]
        gains = _verdict(archive, trial, raw, history)
        if not i:
            continue
        screen, attempt = archive["screen"], study["attempts"][i-1]
        _require(encode(screen["tried"]) == encode([a[0] for a in attempts])
                 and attempt["probes"] == len(screen["rows"])
                 and encode(attempt["numeric_arms"]) == encode(archive["mmvq_test"]["arms"]))
        for key in ("partial_advice", "stagger_feedback", "tail_advice"):
            _require(encode(screen["wave"][key]) == encode(runtime[key]))
        attempts.append((trial["strategy"], gains, _held(archive, raw["orders"])))
    return _fit(attempts)


def _derive(path, digest):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None)
    study = json.loads(raw)
    trials = study["trials"]
    runtime = study["scope"]["runtime"]
    if (runtime.get("tail_dispatch") != wave_policy.TAIL or "early_dispatch" in runtime
            or runtime.get("mixed_policy") != mixed_policy.VERSION
            or len(trials) != len(load_advice._BUNDLES) or any(t["status"] != "veto" for t in trials[1:])):
        return None
    wave_policy.stagger_enabled(study["scope"], None)
    sources = [runtime[k]["source"] for k in ("stagger_feedback", "partial_advice", "tail_advice")]
    _require(len({digest, *sources}) == 4 and study["scope"]["runtime"]["load_advice"]["source"] == sources[0]
             and study["g2_throughput_floor"] == study["raw_recalculation"][1]["throughput_floor"]
             and encode(study["strategy"]) == encode(trials[-1]["strategy"])
             and encode(study["numeric_arms"]) == encode(study["attempts"][-1]["numeric_arms"]))
    load_advice._observations(path.parent, study)
    join_history._check_panels(path.parent, study, runtime["stagger_prefix"])
    suggestion = _replay(path.parent, study)
    return None if suggestion is None else dict(suggestion, source=digest)


def derive(path, digest):
    """Return bounded search advice or None. Malformed receipts fail closed."""
    try:
        return _derive(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid early-stream receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256)).decode())


if __name__ == "__main__":
    main()
