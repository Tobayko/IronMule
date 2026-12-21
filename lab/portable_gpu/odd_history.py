"""Check whether a vetoed tail study supports a selective short-triple experiment.

The HTTP records establish prompt lengths and TTFT, not adjacency in the FIFO
or a causal effect. This offline reader grants no serving or promotion rights.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import load_memory, wave_policy
from ironmule._experience_store import encode, sha

from . import early_history, generation_bundle, load_advice, paired_35b, paired_watch


def _require(ok):
    if not ok:
        raise ValueError("unbound odd-triple evidence")


def _order(period, record, seed, order, seen):
    """Rebuild the pooled quality tail on B and both local controls."""
    arms = period["arms"]
    _require(period["seed"] == record["seed"] == seed
             and [arm["name"] for arm in arms] == record["order"] == list(order))
    expected = paired_35b._workload(seed)[1]
    tails, identities = {}, set()
    for arm in arms:
        name, result = arm["name"], arm["result"]
        waves = result["quality_waves"]
        _require(result["passed"] is True and result["seed"] == seed
                 and result["workload_sha256"] == paired_35b.workload_digest(seed)
                 and [w["width"] for w in waves] == [16, 2])
        paired_35b._verify_waves(expected, waves)
        wide, pair = (w["requests"] for w in waves)
        identity = sha(encode([wide, pair]))
        _require(identity not in seen)
        seen.add(identity)
        identities.add(encode(paired_watch._answers(result)))
        metrics = paired_35b._metrics(waves)
        _require(metrics.pop("accuracy") == 1 and encode(metrics) == encode(record["per_load"][name]["quality"]))
        # Nearest-rank p95 of 18 is rank 18. A tie cannot identify the
        # slowest request, and the two-request wave must not set the tail.
        last = [r for r in wide + pair if r["ttft_ms"] == metrics["ttft_p95_ms"]]
        if len(last) != 1 or last[0] not in wide:
            return None
        tails[name] = last[0]
        if name == "B":
            lengths = [r["prompt_tokens"] for r in wide if 43 <= r["prompt_tokens"] <= 64]
            if len(lengths) != 5 or len(set(lengths)) != 1 or pair[0]["prompt_tokens"] == pair[1]["prompt_tokens"]:
                return None
    _require(len(identities) == 1)
    control = min(tails[k]["ttft_ms"] for k in ("A", "AA"))
    lost = tails["B"]["ttft_ms"] > control
    _require(lost == (load_memory._gains(record, "quality")["ttft_p95_ms"] < 0))
    return lengths, lost, tails["B"]["prompt_tokens"] == lengths[0]


def _fit(attempts):
    """Keep both orders of three different rejected successors, including wins."""
    _require(len(attempts) == 3 and len({encode(a[0]) for a in attempts}) == 3)
    observations, seen, affected, orders = [], set(), set(), set()
    for i, (_, periods, raw) in enumerate(attempts):
        _require(raw["qualified"] is False)
        for period, record, seed, order in zip(periods, raw["orders"], paired_35b.SEEDS, paired_watch.ORDERS, strict=True):
            point = _order(period, record, seed, order, seen)
            if point is None:
                return None
            lengths, lost, matched = point
            _require(lost == (f"{','.join(order)}: quality ttft_p95_ms regressed" in raw["reasons"]))
            if lost:
                affected.add(i)
                orders.add(seed)
            observations.append((lengths, lost, matched))
    group = observations[0][0]
    if len(affected) < 2 or orders != set(paired_35b.SEEDS) or any(row[0] != group for row in observations):
        return None
    return {"dispatch": wave_policy.ODD, "orders": len(observations), "equal_prompts": len(group),
            "adverse_orders": sum(lost for _, lost, _ in observations), "adverse_attempts": len(affected),
            "equal_length_tails": sum(matched for _, _, matched in observations),
            "adverse_equal_length_tails": sum(lost and matched for _, lost, matched in observations)}


def _derive(path, digest):
    # The preceding V15 reader replays the watcher, direct search, restart,
    # history, learned floors and numeric controls. Use the same digest for
    # the independently reopened raw requests, never the public summary.
    prior = early_history.derive(path, digest)
    if prior is None:
        return None
    raw = generation_bundle._read(path)
    _require(prior["source"] == digest == sha(raw) and prior["dispatch"] == wave_policy.EARLY)
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    runtime = study["scope"]["runtime"]
    if runtime["stagger_prefix"] != 7 or "odd_dispatch" in runtime:
        return None
    previous, attempts = {}, []
    for i, (name, trial, recorded) in enumerate(zip(load_advice._BUNDLES, study["trials"],
                                                    study["raw_recalculation"], strict=True)):
        archive = load_advice._receipt(path.parent / name, study["transfers"][name], previous, trial)
        if i:
            _require(trial["status"] == "veto" and "odd_triple" not in trial["strategy"])
            attempts.append((trial["strategy"], archive["rounds"], recorded))
    advice = _fit(attempts)
    return None if advice is None else dict(advice, source=digest)


def derive(path, digest):
    """Return compact counts, abstain on inadequate evidence and reject malformed archives."""
    try:
        return _derive(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid odd-triple receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256)).decode())


if __name__ == "__main__":
    main()
