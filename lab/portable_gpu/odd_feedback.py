"""Learn a search exclusion from a complete, pinned odd-triple study.

A failed greedy comparison disqualifies a direct probe. It does not show
which answer changed or explain the HTTP veto of another, non-odd plan.
"""
from __future__ import annotations

import argparse
import json
import zlib
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ironmule import experience, load_memory, mixed_policy, ttft_policy, wave_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import (
    early_history,
    generation_bundle,
    generation_history,
    load_advice,
    paired_35b,
    paired_watch,
)

KIND = "cuda.odd.feedback.v1"


def _require(ok):
    if not ok:
        raise ValueError("unbound odd-triple feedback")


def _outputs(sample):
    panel = sample["mixed"]
    _require(panel["split"] == [2, 10] and panel["stagger"]["split"] == 7)
    return (sample["digest"], sample["compact"], panel["digest"],
            *panel["split_digests"], panel["stagger"]["digest"])


def _screen(archive, seen):
    """Count only one-variable pairs after the watcher has replayed the search."""
    screen, plan = archive["screen"], archive["scope"]["strategy"]
    if "odd_triple" in plan:
        return None
    groups, candidates = defaultdict(list), {}
    for row in screen["rows"]:
        settings, sample = row["plan"], row["sample"]
        key = encode(settings)
        groups[key].append(sample)
        if "odd_triple" in settings:
            candidates[key] = settings
    _require(all(len(pair) == 2 for pair in groups.values())
             and encode(plan) in groups and encode(screen["baseline"]) in groups)
    if len(candidates) != 2 or {p["packed"] for p in candidates.values()} != {0, 1}:
        return None
    for candidate in candidates.values():
        # Keep pack, layout, waits, burst and all three CUDA column choices fixed.
        anchor = {k: v for k, v in candidate.items() if k != "odd_triple"}
        _require(candidate["burst"] == 1 and encode(anchor) in groups)
    controls = groups[encode(screen["baseline"])]
    expected = _outputs(controls[0])
    confirmation = {"plan": plan, "sample": archive["confirmation"]}
    for row in (*screen["rows"], confirmation):
        settings, sample = row["plan"], row["sample"]
        ttft_policy.check_dispatch(sample, settings)
        panel = sample["mixed"]
        # Re-labelling a recorded sample cannot supply a second observation.
        key = sha(encode([sample["elapsed"], panel["elapsed"], panel["stagger"]["elapsed"]]))
        _require(key not in seen)
        seen.add(key)
        expected_greedy = "odd_triple" not in settings
        if (panel["greedy"] is not expected_greedy
                or _outputs(sample) != expected or not ttft_policy.stagger_active(settings, sample)):
            return None
    return expected, sum(len(groups[k]) for k in candidates)


def _recovery(folder, study, names, origin):
    """Match the recorded restart to the final export and replay the rollback canaries."""
    scope, trials, pins = study["scope"], study["trials"], study["transfers"]
    raw = generation_bundle._read(folder / "audit.json")
    _require(sha(raw) == pins["audit.json"])
    audit = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    status, worker = audit["restart"], audit["worker"]
    _require(type(audit["trials"]) is int and audit["trials"] == len(trials) and audit["original_unchanged"] is True
             and audit["changed_device_digest"] == "isolated" and audit["missing_revision"] == "blocked"
             and type(audit["damaged_artifacts"]) is int and audit["damaged_artifacts"] > 0
             and encode(origin) != encode(scope["binary"])
             and sha(encode(origin)) == study["records"][0]["origin_binary_sha256"])
    # _receipt has already bounded each member and rejected duplicate names.
    name = load_advice._BUNDLES[-1]
    raw = generation_bundle._read(folder / name, generation_bundle._MAX_TOTAL)
    _require(sha(raw) == pins[name])
    with ZipFile(BytesIO(raw)) as bundle:
        def read(member):
            return json.loads(bundle.read(member), object_pairs_hook=paired_watch._unique_pairs)

        prior = None
        for revision, (member, trial) in enumerate(zip(names, trials, strict=True), 1):
            before = read(member.replace("/archive.json", "/before.json"))
            after = read(member.replace("/archive.json", "/after.json"))
            if prior is None:
                _require(encode([before["revision"], before["generation"], before["active"], before["event"]])
                         == encode([0, 0, None, None]))
            else:
                _require(encode(before) == encode(prior))
            _require(after["event"] == trial["event"] and after["active"] == trials[0]["event"]
                     and encode([after["revision"], after["generation"]]) == encode([revision, 1])
                     and encode(after["origin_binary"]) == encode(origin)
                     and encode(after["champion_shape"]) == encode(scope["shape"]))
            prior = after
        _require(encode(prior) == encode(status) == encode(read("status.json")))
    restored = worker["after"]
    _require(worker["stale_restore"] == "blocked" and worker["failure"] == "injected managed session exception"
             and encode([restored["active"], restored["generation"], restored["revision"]])
             == encode([None, 0, status["revision"] + 1]) and DIGEST.fullmatch(restored["event"])
             and restored["event"] not in {t["event"] for t in trials})
    generation_history.check_canary(worker["champion"], scope)
    paired_watch.check_worker(worker["restored"], dict(scope, binary=origin), "A", 1)
    _require(worker["restored"]["compact"] == worker["restored"]["fallback"] == 0)


def _attempt(archive, attempt, parent, tried):
    """The compact nomination must agree with the direct controls and fresh binary."""
    screen, plan = archive["screen"], archive["scope"]["strategy"]
    _require(encode(attempt["strategy"]) == encode(plan))
    _require(screen["feedback"]["parent"] == parent == plan["layout"]["parent"]
             and screen["wave"]["odd"] == wave_policy.ODD and encode(screen["tried"]) == encode(tried)
             and ttft_policy._key(plan) not in map(ttft_policy._key, tried)
             and attempt["probes"] == len(screen["rows"]) and attempt["selection"] == "adaptive_search"
             and encode(attempt["numeric_arms"]) == encode(archive["mmvq_test"]["arms"]))
    direct = attempt["direct_stagger"]
    for key, settings in (("controls", screen["baseline"]), ("nominated", plan)):
        points = [r["sample"]["mixed"]["stagger"] for r in screen["rows"] if r["plan"] == settings]
        _require(len(points) == 2 and encode(points) == encode(direct[key]))
    _require(direct["deferrals"] == [] and
             encode(archive["confirmation"]["mixed"]["stagger"]) == encode(direct["confirmation"]))
    mapped = len(screen["rows"]) // 2 - 1
    _require(type(attempt["probes"]) is int and type(attempt["unique_direct_candidates"]) is int
             and attempt["unique_direct_candidates"] == mapped
             and encode(attempt["mapped_probe_counts"]) == encode([2] * mapped))


def _fit(panels):
    """Abstain if one repetition or one original fingerprint disagrees."""
    if len(panels) != 3 or None in panels or len(set(panels)) != 1:
        return None
    _require(all(count == 4 for _, count in panels))
    return {"split": 7, "failed": sum(count for _, count in panels), "attempts": len(panels)}


def _replay(folder, study):
    previous, history, tried, seen, panels = {}, [], [], set(), []
    trials, pins = study["trials"], study["transfers"]
    for i, (name, trial, raw) in enumerate(zip(load_advice._BUNDLES, trials, study["raw_recalculation"], strict=True)):
        archive = load_advice._receipt(folder / name, pins[name], previous, trial)
        # Recompute both orders, answers, learned floors, numeric gates and
        # the complete ordered search, including dispatch and binary identity.
        early_history._verdict(archive, trial, raw, history)
        if not i:
            origin = archive["origin_binary"]
            continue
        _attempt(archive, study["attempts"][i - 1], trials[0]["event"], tried)
        panels.append(_screen(archive, seen))
        tried.append(trial["strategy"])
    _recovery(folder, study, previous, origin)
    result = _fit(panels)
    if result is not None:
        _require(all(a["nominated_odd_triples"] == [] for a in study["attempts"]))
    return result


def _learn(path, digest):
    raw = generation_bundle._read(path)
    _require(sha(raw) == digest)
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    trials, scope = study["trials"], study["scope"]
    runtime = scope["runtime"]
    if (len(trials) != 4 or any(t["status"] != "veto" for t in trials[1:])
            or runtime.get("odd_dispatch") != wave_policy.ODD or runtime.get("mixed_policy") != mixed_policy.VERSION
            or runtime.get("stagger_prefix") != 7 or "odd_diagnosis" in runtime):
        return None
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None and wave_policy.stagger_enabled(scope, None))
    sources = [runtime[k]["source"] for k in ("stagger_feedback", "partial_advice", "tail_advice")]
    _require(len({digest, *sources}) == 4 and runtime["load_advice"]["source"] == sources[0]
             and study["g2_throughput_floor"] == study["raw_recalculation"][1]["throughput_floor"]
             and encode(study["strategy"]) == encode(trials[-1]["strategy"])
             and encode(study["numeric_arms"]) == encode(study["attempts"][-1]["numeric_arms"]))
    load_advice._observations(path.parent, study)
    counts = _replay(path.parent, study)
    return None if counts is None else (profile, dict(counts, source=digest))


def _remember(store, profile, advice):
    binding = profile["binding"]
    _require(encode(advice) == encode({"source": binding["source"], "split": 7, "failed": 12, "attempts": 3}))
    source = load_memory.store(store, profile)
    _require(encode(load_memory.restore(store, source)) == encode(profile))
    memory = experience.Memory(Path(store) / "load-advice")
    payload = {"advice": advice, "serving_authorized": False}
    key = memory.append(KIND, binding, payload, dependencies=[source])
    for entry in memory.entries(kind=KIND, scope=binding):
        if entry["id"] == key:
            _require(not entry["imported"] and entry["dependencies"] == [source]
                     and encode(entry["payload"]) == encode(payload))
            return entry["payload"]["advice"]
    raise ValueError("missing local odd-triple feedback")


def derive(path, digest, store):
    """Reopen all evidence on every call. Prior advice cannot fill a missing observation."""
    try:
        result = _learn(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid odd-triple feedback receipts") from exc
    return None if result is None else _remember(store, *result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256, args.store)).decode())


if __name__ == "__main__":
    main()
