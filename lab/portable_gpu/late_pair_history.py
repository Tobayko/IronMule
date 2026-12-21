"""Screen a no-wait poll after the first native pair of a three-request prefix.

The traces can establish a missed rendezvous and a four-way tail loss. They
cannot establish when the fourth job would have been available for another
poll, its effect on latency, or any right to change serving behavior.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import arrival_policy, experience, load_memory, mixed_policy, wave_policy
from ironmule._experience_store import encode, sha

from . import (
    arrival_watch,
    early_history,
    generation_bundle,
    join_history,
    load_advice,
    odd_feedback,
    paired_35b,
    paired_watch,
    wave_watch,
)

KIND = "cuda.late_pair.history.v1"


def _require(ok):
    if not ok:
        raise ValueError("unbound four-way pair evidence")


def _wave(previous, wave, plan, threshold):
    """Keep actual native calls separate from inferred FIFO opportunities."""
    current = wave["worker"]
    before, after = previous["prefill"], current["prefill"]
    trace = current["arrivals"]
    _require(trace["groups"] - previous["arrivals"]["groups"] == 1
             and all(r["prompt_tokens"] == 149 and r.get("hardware_probe", False) is False
                     and r.get("stream", True) is True and r.get("max_tokens", paired_35b.COPY_LIMIT) == paired_35b.COPY_LIMIT
                     for r in wave["requests"]))
    event = trace["events"][-1]
    candidate = plan is not None
    _require(arrival_watch._event(event, plan or {}, drain=True, dispatch=candidate, dual=candidate,
                                  partial=threshold, early=bool(threshold)) == 4)
    calls = wave_watch._delta(before, after, "calls", 2)
    _require(wave_watch._delta(before, after, "prompts", 4) == 2 * calls
             and wave_watch._delta(before, after, "rows", 596) == 298 * calls)
    counts = tuple(wave_watch._delta(before, after, key, 1)
                   for key in ("odd_checks", "odd_waits", "odd_caught"))
    missed = (candidate and threshold > 0 and calls == 1 and counts == (1, 1, 0)
              and event["depth"] == 1 and event["drained"] == 2 and event["streamed"] == 1
              and event["dispatch"]["consumers"] == 3 and event["early"] is event["partial"] is None
              and event["joined"] == event["waited_us"] == event["limit_ms"] == 0)
    return calls, counts, [event] if event.get("early") is not None else [], missed


def _arm(arm, summary, scope, seen):
    """Bind all four copy waves to their request times and preceding snapshots."""
    name, result = arm["name"], arm["result"]
    plan = scope["strategy"] if name == "B" else None
    threshold = arrival_policy.partial_threshold(scope, plan)
    metrics = paired_35b.replay(result)["4"]
    _require(metrics.pop("accuracy") == 1 and encode(metrics) == encode(summary["per_load"][name]["4"]))
    previous, records, times, misses = arm["before"], [], [], []
    for wave in result["copy_waves"]:
        if wave["width"] == 4:
            sample = [r["ttft_ms"] for r in wave["requests"]]
            key = sha(encode([[r["ttft_ms"], r["latency_ms"]] for r in wave["requests"]]))
            _require(key not in seen)
            seen.add(key)
            counters = _wave(previous, wave, plan, threshold)
            records.append(counters)
            times.extend(sample)
            if counters[3]:
                misses.append(max(sample))
        previous = wave["worker"]
    _require(len(records) == 4 and len(times) == 16 and max(times) == metrics["ttft_p95_ms"])
    pairs = sum(r[0] for r in records)
    expected = {"prefill_pairs": pairs, "grouped": 2 * pairs, "ungrouped": 16 - 2 * pairs,
                "incompletely_grouped_waves": sum(r[0] < 2 for r in records),
                "early_events_by_wave": [r[2] for r in records], "early_enabled": bool(threshold),
                "early_count": sum(len(r[2]) for r in records), "groups": 4, "requests": 16, "waves": 4}
    for i, key in enumerate(("odd_checks", "odd_waits", "odd_caught")):
        expected[key] = sum(r[1][i] for r in records)
    panel = summary["arrivals"][name]["4"]
    _require(encode({k: panel[k] for k in expected}) == encode(expected))
    return pairs, sorted(times)[-2:], misses


def _isolate(arms, gains):
    """Only one TTFT may exceed the stronger control, on the one missed-pair wave."""
    ref = min(arms[k][1][-1] for k in ("A", "AA"))
    pairs, (next_last, last), misses = arms["B"]
    _require((last > ref) == (gains["ttft_p95_ms"] < 0))
    if any(arms[k][0] != 8 for k in ("A", "AA")):
        return None
    if pairs == 8 and not misses and last < ref:
        return False
    if (pairs == 7 and misses == [last] and next_last < ref < last
            and all(gains[key] > 0 for key in ("ttft_p50_ms", *paired_35b.HIGHER))):
        return True
    return None


def _orders(archive, raw, seen):
    results = []
    for period, row, seed, order in zip(archive["rounds"], raw["orders"], paired_35b.SEEDS,
                                        paired_watch.ORDERS, strict=True):
        _require(period["seed"] == row["seed"] == seed and row["order"] == list(order)
                 and [arm["name"] for arm in period["arms"]] == list(order)
                 and all(arm["result"]["seed"] == seed for arm in period["arms"])
                 and len({encode(paired_watch._answers(arm["result"])) for arm in period["arms"]}) == 1)
        arms = {arm["name"]: _arm(arm, row, archive["scope"], seen) for arm in period["arms"]}
        gains = load_memory._gains(row, "4")
        _require((gains["ttft_p95_ms"] < 0) == (f"{','.join(order)}: 4 ttft_p95_ms regressed" in raw["reasons"]))
        results.append(_isolate(arms, gains))
    return results


def _fit(studies):
    return wave_policy.late_pair_support(studies)


def _study(path, digest, *, current):
    raw = generation_bundle._read(path)
    _require(sha(raw) == digest)
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    trials, runtime = study["trials"], study["scope"]["runtime"]
    if (len(trials) != 4 or any(t["status"] != "veto" for t in trials[1:])
            or runtime.get("early_dispatch") != wave_policy.EARLY or runtime.get("mixed_policy") != mixed_policy.VERSION
            or runtime.get("stagger_prefix") != 7 or "packet_dispatch" in runtime
            or ("odd_dispatch" in runtime) != current or current and runtime["odd_dispatch"] != wave_policy.ODD):
        return None
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None and wave_policy.stagger_enabled(study["scope"], None)
             and study["g2_throughput_floor"] == study["raw_recalculation"][1]["throughput_floor"]
             and encode(study["strategy"]) == encode(trials[-1]["strategy"])
             and encode(study["numeric_arms"]) == encode(study["attempts"][-1]["numeric_arms"]))
    return study, profile


def _replay(folder, study, seen, *, current):
    # odd_feedback.derive replays V17 in full. Apply the same watcher and
    # recovery gates to the earlier pre-reader experiment without odd probes.
    if not current:
        load_advice._observations(folder, study)
        join_history._check_panels(folder, study, 7)
    previous, history, tried, orders = {}, [], [], []
    for i, (name, trial, raw) in enumerate(zip(
            load_advice._BUNDLES, study["trials"], study["raw_recalculation"], strict=True)):
        archive = load_advice._receipt(folder / name, study["transfers"][name], previous, trial)
        if not current:
            early_history._verdict(archive, trial, raw, history)
        if not i:
            origin = archive["origin_binary"]
            continue
        attempt, screen = study["attempts"][i - 1], archive["screen"]
        _require(encode(archive["champion"]) == encode(study["scope"])
                 and encode(screen["tried"]) == encode(tried) and trial["strategy"] not in tried
                 and screen["feedback"]["parent"] == study["trials"][0]["event"]
                 and attempt["probes"] == len(screen["rows"]) and attempt["selection"] == "adaptive_search"
                 and encode(attempt["numeric_arms"]) == encode(archive["mmvq_test"]["arms"]))
        orders.append(_orders(archive, raw, seen))
        tried.append(trial["strategy"])
    if not current:
        odd_feedback._recovery(folder, study, previous, origin)
    return orders


def _remember(store, previous, current, prior, advice):
    """Keep both local sources. Never replace a missing dependency with an imported record."""
    memory = experience.Memory(Path(store) / "load-advice")
    binding = current["binding"]
    _require(previous["binding"]["task"] == binding["task"]
             and previous["binding"]["source"] == advice["source"] != advice["current"]
             and prior["source"] == binding["source"] == advice["current"])
    rows = list(memory.entries(kind=odd_feedback.KIND, scope=binding))
    _require(len(rows) == 1 and not rows[0]["imported"] and len(rows[0]["dependencies"]) == 1
             and encode(rows[0]["payload"]) == encode({"advice": prior, "serving_authorized": False})
             and encode(load_memory.restore(store, rows[0]["dependencies"][0])) == encode(current))
    earlier = load_memory.store(store, previous)
    _require(encode(load_memory.restore(store, earlier)) == encode(previous))
    deps = [earlier, rows[0]["id"]]
    payload = {"advice": advice, "serving_authorized": False}
    key = memory.append(KIND, binding, payload, dependencies=deps)
    entries = [e for e in memory.entries(kind=KIND, scope=binding) if e["id"] == key]
    _require(len(entries) == 1 and not entries[0]["imported"] and entries[0]["dependencies"] == deps
             and encode(entries[0]["payload"]) == encode(payload))
    return entries[0]["payload"]["advice"]


def _proposal(previous_path, previous_digest, current_path, current_digest, store, prior, *, report=False):
    """Use only the current exclusion just obtained from odd_feedback.derive."""
    _require(previous_digest != current_digest)
    previous_path, current_path = Path(previous_path), Path(current_path)
    earlier = _study(previous_path, previous_digest, current=False)
    latest = _study(current_path, current_digest, current=True)
    if earlier is None or latest is None or prior is None:
        return None
    previous, old_profile = earlier
    current, profile = latest
    _require(set(previous["transfers"].values()).isdisjoint(current["transfers"].values())
             and len({r["event"] for study in (previous, current) for r in study["trials"]}) == 8)
    _require(encode(prior) == encode({"source": current_digest, "split": 7, "failed": 12, "attempts": 3}))
    seen = set()
    studies = [_replay(previous_path.parent, previous, seen, current=False),
               _replay(current_path.parent, current, seen, current=True)]
    result = _fit(studies)
    if result is None:
        # A caller requesting an explanation may continue an independent mixed
        # experiment. This branch is reachable only after both full replays.
        if not report:
            return None
        abstention = {"source": previous_digest, "current": current_digest, "observations": studies}
        return _remember(store, old_profile, profile, prior, abstention)
    advice = dict(result, source=previous_digest, current=current_digest)
    target = dict(current["scope"]["runtime"], narrow_advice=prior,
                  late_pair_dispatch=wave_policy.LATE_PAIR, late_pair_advice=advice)
    target.pop("odd_dispatch")
    wave_policy.check_late_pair_advice(target)
    return _remember(store, old_profile, profile, prior, advice)


def derive(previous_path, previous_digest, current_path, current_digest, store):
    """Return only counts and provenance, or abstain on conflicting evidence."""
    try:
        _require(previous_digest != current_digest
                 and sha(generation_bundle._read(Path(previous_path))) == previous_digest)
        prior = odd_feedback.derive(current_path, current_digest, store)
        return _proposal(previous_path, previous_digest, current_path, current_digest, store, prior)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid four-way pair receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--previous-sha256", required=True)
    parser.add_argument("--current-sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.previous, args.previous_sha256, args.current, args.current_sha256, args.store)).decode())


if __name__ == "__main__":
    main()
