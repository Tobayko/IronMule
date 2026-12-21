"""Propose a private first-pair experiment after replay of a pinned mixed study.

This is a lab suggestion only. It is never a generation, worker setting or
serving capability. No past device timing becomes a new device's baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import encode, sha

from . import generation_bundle, load_advice, odd_feedback, packet_history, paired_watch

KIND = "cuda.mixed.pair_first.lab.v1"


def _require(ok):
    if not ok:
        raise ValueError("unbound pair-first study")


def _support(period, row, controls):
    """Return None for no complete suffix. False means contradictory or ambiguous evidence."""
    panel = row["arrivals"]["B"]["quality"]
    full = [event for event in panel["early_events_by_wave"][0]
            if event["dispatch"]["consumers"] + event["early"]["sent"] == 16]
    if not full:
        return None
    event, = full
    # _orders has reconciled this event against the actual FIFO ring.
    if event["early"]["gaps_us"][-1] <= event["dispatch"]["sent_us"]:
        return False
    waves = next(arm["result"]["quality_waves"] for arm in period["arms"] if arm["name"] == "B")
    wide, short = waves
    lengths = [item["prompt_tokens"] for item in wide["requests"]]
    scanned = event["partial"]["width"]
    # With more prompts than distinct possible lengths, some equal pair
    # is guaranteed. Neither the FIFO order nor a specific pair is known.
    if (not 1 < len(set(lengths)) < scanned < 16 or not all(2 <= n <= 64 for n in lengths)
            or scanned <= max(lengths.count(n) for n in lengths)):
        return False
    last = max(item["ttft_ms"] for item in wide["requests"])
    _require(last == row["per_load"]["B"]["quality"]["ttft_p95_ms"]
             and last > max(item["ttft_ms"] for item in short["requests"]))
    count = panel["prefill_pairs_by_wave"][0]
    stronger = [p95 for pairs, p95 in controls if pairs > count]
    return bool(stronger) and max(stronger) < last


def _fit(groups):
    _require(len(groups) == 3 and all(len(group) == 2 for group in groups)
             and all(value is None or type(value) is bool for group in groups for value in group))
    if any(False in group for group in groups):
        return False
    return sum(any(group) for group in groups) >= 2 and all(map(any, zip(*groups, strict=True)))


def _review(path, digest):
    raw = generation_bundle._read(path)
    _require(sha(raw) == digest)
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    previous, seen, groups = {}, set(), []
    for index, (filename, trial, recorded) in enumerate(zip(
            load_advice._BUNDLES, study["trials"], study["raw_recalculation"], strict=True)):
        archive = load_advice._receipt(path.parent / filename, study["transfers"][filename], previous, trial)
        if not index:
            continue
        _require(encode(archive["champion"]) == encode(study["scope"]))
        orders = packet_history._orders(archive, recorded, seen)
        groups.append([_support(period, row, (a, aa)) for period, row, (a, aa, _) in zip(
            archive["rounds"], recorded["orders"], orders, strict=True)])
    return groups


def derive(path, digest, store):
    """Bind one local, non-serving decision to the replayed triple exclusion."""
    advice = odd_feedback.derive(path, digest, store)
    if advice is None:
        return None
    groups = _review(Path(path), digest)
    proposed = _fit(groups)
    memory = experience.Memory(Path(store) / "load-advice")
    memory.verify()
    source, = [e for e in memory.entries(kind=odd_feedback.KIND) if e["scope"]["source"] == digest]
    _require(not source["imported"] and encode(source["payload"]) == encode(
        {"advice": advice, "serving_authorized": False}))
    payload = {"candidate": "pair-first-v1" if proposed else None, "late_groups": groups,
               "scope": "isolated-probes-only", "performance_evidence": False, "serving_authorized": False}
    dependencies = [source["id"]]
    key = memory.append(KIND, source["scope"], payload, dependencies=dependencies)
    memory.verify()
    row, = [e for e in memory.entries(kind=KIND, scope=source["scope"]) if e["id"] == key]
    _require(not row["imported"] and row["dependencies"] == dependencies and encode(row["payload"]) == encode(payload))
    return row["payload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256, args.store)).decode())


if __name__ == "__main__":
    main()
