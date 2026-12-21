"""Screen a no-wait full-packet experiment against a pinned odd-triple study.

The two unchanged G1 arms supply the pairing comparison. A complete B suffix
at the pre-reader poll can still be too late for the first command. Rule
out suffixes that arrived at or after send completion. Earlier timestamps
are necessary but cannot prove availability at the pre-write snapshot.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import arrival_policy, load_memory, wave_policy
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    load_advice,
    odd_feedback,
    paired_35b,
    paired_watch,
    wave_watch,
)


def _require(ok):
    if not ok:
        raise ValueError("unbound full-packet evidence")


def _control(result, panel, recorded):
    """Reconstruct G1's paired calls and the actual last TTFT from the 16-wide wave."""
    waves = result["quality_waves"]
    _require([w["width"] for w in waves] == [16, 2])
    paired_35b._verify_waves(paired_35b._workload(result["seed"])[1], waves)
    metrics = paired_35b._metrics(waves)
    _require(metrics.pop("accuracy") == 1 and encode(metrics) == encode(recorded))
    previous = result["copy_waves"][-1]["worker"]["prefill"]
    counts = []
    for wave in waves:
        current = wave["worker"]["prefill"]
        lengths = [r["prompt_tokens"] for r in wave["requests"]]
        _require(all({"calls", "prompts", "rows"} <= state.keys() and state["enabled"] is True
                     for state in (previous, current)))
        pairs = wave_watch._delta(previous, current, "calls", wave["width"] // 2)
        prompts = wave_watch._delta(previous, current, "prompts", wave["width"])
        rows = wave_watch._delta(previous, current, "rows", sum(lengths))
        _require(prompts == 2 * pairs and wave_watch._feasible(lengths, pairs, 0, rows))
        counts.append(pairs)
        previous = current
    expected = {"prefill_pairs": counts[0], "prefill_pairs_by_wave": counts, "grouped": 2 * counts[0],
                "long_triples": 0, "short_triples": 0, "short_quads": 0, "odd_triples_by_wave": [0, 0],
                "odd_triple_enabled": False, "early_enabled": False, "partial_enabled": False}
    _require(counts[1] == 0 and encode({k: panel[k] for k in expected}) == encode(expected))
    wide, short = [max(r["ttft_ms"] for r in wave["requests"]) for wave in waves]
    _require(metrics["ttft_p95_ms"] == wide > short)
    return counts[0], wide


def _packet(period, index, scope, panel):
    """Validate every write before excluding complete but demonstrably late groups."""
    events = load_advice._events(period, scope, index)
    held = [e for e in events if e.get("partial") is not None]
    writes = [e for e in events if e.get("early") is not None]
    enabled = arrival_policy.early_dispatch(scope, scope["strategy"])
    _require(panel["early_enabled"] is panel["partial_enabled"] is enabled
             and encode([held, []]) == encode(panel["partial_events_by_wave"])
             == encode([writes, []]) == encode(panel["early_events_by_wave"])
             and encode([panel["early_count"], panel["partial_count"], panel["early_sent"], panel["partial_held"]])
             == encode([len(writes), len(held), sum(e["early"]["sent"] for e in writes),
                        sum(e["partial"]["matched"] for e in held)]))
    count = 0
    for e in writes:
        _require(enabled and e["early"]["max_tokens"] == e["partial"]["max_tokens"] == paired_35b.MAX_TOKENS)
        # Validate the FIFO prefix, order of arrivals, handbacks and clocks.
        width = load_memory._early_group(e, True)
        if e["dispatch"]["consumers"] + e["early"]["sent"] == 16:
            _require(width == 16 and len(events) == 1)
            # Both clocks use the same FIFO time origin. Even arrivals
            # during the write may miss the snapshot. Equal microseconds
            # do not resolve that order, so abstain on ties too.
            if e["early"]["gaps_us"][-1] < e["dispatch"]["sent_us"]:
                count += 1
    return count


def _orders(archive, raw, seen):
    evidence = []
    for index, (period, row, seed, order) in enumerate(zip(
            archive["rounds"], raw["orders"], paired_35b.SEEDS, paired_watch.ORDERS, strict=True)):
        _require(period["seed"] == row["seed"] == seed
                 and [arm["name"] for arm in period["arms"]] == row["order"] == list(order))
        controls, identities = {}, set()
        for arm in period["arms"]:
            name, result = arm["name"], arm["result"]
            _require(result["seed"] == seed and result["passed"] is True)
            identities.add(encode(paired_watch._answers(result)))
            key = sha(encode([w["requests"] for w in result["quality_waves"]]))
            _require(key not in seen)
            seen.add(key)
            if name in ("A", "AA"):
                controls[name] = _control(result, row["arrivals"][name]["quality"],
                                          row["per_load"][name]["quality"])
        _require(len(identities) == 1)
        full = _packet(period, index, archive["scope"], row["arrivals"]["B"]["quality"])
        evidence.append((controls["A"], controls["AA"], full))
    return evidence


def _fit(attempts):
    _require(len(attempts) == 3 and all(len(group) == 2 for group in attempts))
    supporters = set()
    pairs = packets = 0
    for i, group in enumerate(attempts):
        for (a, first), (aa, second), full in group:
            packets += full
            if a == aa:
                continue
            if (a - aa) * (first - second) >= 0:
                return None
            pairs += 1
            supporters.add(i)
    if len(supporters) < 2 or not packets:
        return None
    return {"pairs": pairs, "packets": packets}


def _derive(path, digest, store):
    # This prerequisite independently replays answers, both HTTP orders,
    # all three direct searches, watcher decisions and the retained champion.
    prior = odd_feedback.derive(path, digest, store)
    if prior is None:
        return None
    return _proposal(path, digest, prior)


def _proposal(path, digest, prior):
    """Use only the exclusion just replayed from this same measurement."""
    raw = generation_bundle._read(path)
    _require(sha(raw) == digest and encode(prior) == encode(
        {"source": digest, "split": 7, "failed": 12, "attempts": 3}))
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    runtime = study["scope"]["runtime"]
    _require(runtime["odd_dispatch"] == wave_policy.ODD and "packet_dispatch" not in runtime)
    previous, seen, attempts = {}, set(), []
    for i, (name, trial, recorded) in enumerate(zip(
            load_advice._BUNDLES, study["trials"], study["raw_recalculation"], strict=True)):
        archive = load_advice._receipt(path.parent / name, study["transfers"][name], previous, trial)
        if i:
            _require(encode(archive["champion"]) == encode(study["scope"]))
            attempts.append(_orders(archive, recorded, seen))
    counts = _fit(attempts)
    if counts is None:
        return None
    advice = dict(prior, **counts)
    target = dict(runtime, packet_dispatch=wave_policy.PACKET, packet_advice=advice)
    target.pop("odd_dispatch")
    wave_policy.check_packet_advice(target)
    return advice


def derive(path, digest, store):
    """Return local probe advice or abstain. No partial study supplies evidence."""
    try:
        return _derive(Path(path), digest, store)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid full-packet receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256, args.store)).decode())


if __name__ == "__main__":
    main()
