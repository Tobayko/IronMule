"""Learn a bounded partial-dispatch experiment from one sealed 35B study.

The direct probes attribute a changed output to synchronized decode. The
separate HTTP observations suggest where to try an alternative. Neither
source estimates a causal speedup or grants permission to replace G1.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import arrival_policy, evolution, load_memory, ttft_policy, wave_policy
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    join_history,
    load_advice,
    paired_35b,
    paired_watch,
    stagger_feedback,
    stagger_outcomes,
)


def _require(ok):
    if not ok:
        raise ValueError("unbound partial-dispatch evidence")


def _threshold(rows, split):
    """Require repeated losses at the learned split, then find the smallest losing prefix."""
    expected = [(i, j) for i in range(1, 4) for j in (1, 2)]
    _require(encode([(r["attempt"], r["order"]) for r in rows]) == encode(expected))
    losses, wins = [], []
    for row in rows:
        if len(row["groups"]) != 1:
            return None
        prefix, suffix = row["groups"][0]
        _require(type(prefix) is type(suffix) is int and prefix > 0 and suffix >= 0 and prefix + suffix == 16
                 and row["dispatch"] == ("partial" if suffix else "full"))
        # Require agreement between width 16 versus its own faster control
        # and pooled output versus the faster *complete* control.
        delta, gain = row["wave_delta_ms"][0], row["pooled_output_gain"]
        point = (prefix, row["attempt"], row["order"])
        if delta < 0 and gain > 0:
            wins.append(point)
        elif suffix and delta > 0 and gain < 0:
            losses.append(point)
        else:
            return None
    target = [(i, j) for n, i, j in losses if n == split]
    if (len({i for i, _ in target}) < 2 or {j for _, j in target} != {1, 2}
            or {j for _, _, j in wins} != {1, 2} or not any(n == 16 for n, _, _ in wins)):
        return None
    boundary = min(n for n, _, _ in losses)
    smaller = [n for n, _, _ in wins if n < 16]
    if not smaller or max(smaller) >= boundary or not 4 <= boundary <= split:
        return None
    return boundary


def _regular_loss(period, timing):
    """Recompute width two from regular copy requests, separate from the mixed tail."""
    rates, lengths = {}, set()
    for arm in period["arms"]:
        name = arm["name"]
        waves = [w for w in arm["result"]["copy_waves"] if w["width"] == 2]
        lengths.add(tuple(r["completion_tokens"] for w in waves for r in w["requests"]))
        metrics = paired_35b._metrics(waves)
        _require(metrics.pop("accuracy") == 1 and encode(metrics) == encode(timing["per_load"][name]["2"]))
        rates[name] = metrics["output_tps"]
    _require(len(lengths) == 1 and set(rates) == {"A", "B", "AA"})
    return rates["B"] < max(rates["A"], rates["AA"])


def _screen(archive, parent, tried, split, seen):
    """Attribute four independent mismatches to one change under both packing settings."""
    screen, history = archive["screen"], archive["watch_history"]
    plan = archive["scope"]["strategy"]
    _require(encode(screen["tried"]) == encode(tried) and plan not in tried and "join" not in plan
             and screen["wave"]["stagger"] == split and screen["feedback"]["parent"] == parent
             and len(history) == len(tried) + 1 and history[0]["status"] == "passed"
             and all(row["active"] == parent for row in history))
    for row, prior in zip(history[1:], tried, strict=True):
        _require(row["status"] == "veto" and row["champion"] == parent and row["strategy"] == sha(encode(prior)))
    evolution.validate_screen(screen, plan, archive["champion"], history=history)
    groups, candidates = {}, {}
    for row in screen["rows"]:
        key = encode(row["plan"])
        groups.setdefault(key, []).append(row["sample"])
        if "join" in row["plan"]:
            candidates[key] = row["plan"]
    _require(all(len(pair) == 2 and encode(pair[0]) != encode(pair[1]) for pair in groups.values()))
    if len(candidates) != 2 or {p["packed"] for p in candidates.values()} != {0, 1}:
        return None
    ref = groups[encode(screen["baseline"])][0]
    expected = stagger_feedback._outputs(ref)
    original = ref["mixed"]["stagger"]["digest"]
    ttft_policy.check_dispatch(archive["confirmation"], plan)
    ttft_policy.check_sample(archive["confirmation"], ref)
    for key, pair in groups.items():
        if key not in candidates:
            for sample in pair:
                ttft_policy.check_sample(sample, ref)
    changed = set()
    for key, candidate in candidates.items():
        anchor = {k: v for k, v in candidate.items() if k != "join"}
        _require(encode(anchor) in groups)
        for sample in groups[key]:
            point = sample["mixed"]["stagger"]
            if (not ttft_policy.stagger_active(candidate, sample) or point["digest"] == original
                    or stagger_feedback._outputs(sample) != expected):
                return None
            fingerprint = sha(encode(sample))
            _require(fingerprint not in seen)
            seen.add(fingerprint)
            changed.add(point["digest"])
    if len(changed) != 1:
        return None
    return expected, original, changed.pop()


def _derive(path, digest):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None)
    study = json.loads(raw)
    runtime = study["scope"]["runtime"]
    trials = study["trials"]
    if (runtime.get("join_dispatch") != wave_policy.JOIN or "partial_advice" in runtime
            or len(trials) != 4 or any(t["status"] != "veto" for t in trials[1:])):
        return None
    # Only generalize a no-wait, burst-enabled dispatch with a real width-two
    # stripe to a test of suffix handling and isolation of that stripe.
    for trial in trials[1:]:
        plan = trial["strategy"]
        if not (plan["burst"] and plan["stripe_map"][0] and arrival_policy.parity_dispatch(study["scope"], plan)):
            return None
    split = runtime["stagger_prefix"]
    prior = runtime["join_advice"]["source"]
    _require(digest not in (prior, runtime["load_advice"]["source"]))
    # Regrade all HTTP requests, bind the FIFO events to B, and verify G1,
    # the direct summaries and the restart against the same cumulative ZIPs.
    report = stagger_outcomes.derive(path, digest)
    join_history._check_panels(path.parent, study, split)
    boundary = _threshold(report["orders"], split)
    if boundary is None:
        return None
    previous, tried, seen, signatures = {}, [], set(), set()
    for i, trial in enumerate(trials):
        name = load_advice._BUNDLES[i]
        archive = load_advice._receipt(path.parent / name, study["transfers"][name], previous, trial)
        if not i:
            continue
        _require(study["attempts"][i-1]["probes"] == len(archive["screen"]["rows"]))
        orders = study["raw_recalculation"][i]["orders"]
        # Both orders must replay. Only the first order consistently lost
        # across searches. This is a reason to probe, never a launch rule.
        losses = [_regular_loss(p, o) for p, o in zip(archive["rounds"], orders, strict=True)]
        if not losses[0]:
            return None
        signatures.add(_screen(archive, trials[0]["event"], tried, split, seen))
        tried.append(trial["strategy"])
    if None in signatures or len(signatures) != 1 or len(seen) != 12:
        return None
    advice = {"source": digest, "split": split, "mismatches": len(seen), "threshold": boundary}
    arrival_policy.check_partial_advice(advice, split, prior)
    return advice


def derive(path, digest):
    """Return only advisory search knobs, or None without consistent evidence."""
    try:
        return _derive(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid partial-dispatch receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256)).decode())


if __name__ == "__main__":
    main()
