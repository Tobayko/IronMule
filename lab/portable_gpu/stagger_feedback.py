"""Learn a repeated split-specific output mismatch from a pinned, replayed study.

The only output is a search suggestion. Always reread the raw receipts, including
after restart. Earlier advice, timings and imported records cannot replace them.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import evolution, experience, load_memory, ttft_policy, wave_policy
from ironmule._experience_store import encode, sha

from . import generation_bundle, load_advice, paired_35b, paired_watch

KIND = "cuda.stagger.feedback.v1"


def _require(ok):
    if not ok:
        raise ValueError("unbound stagger feedback")


def _outputs(sample):
    """The original direct panel, the joint delayed panel and both old splits."""
    panel = sample["mixed"]
    _require(panel["greedy"] is True and panel["split"] == [2, 10])
    return sample["digest"], sample["compact"], panel["digest"], *panel["split_digests"]


def _screen(archive, plan, parent, tried, split):
    screen, history = archive["screen"], archive["watch_history"]
    _require(encode(screen["tried"]) == encode(tried) and plan not in tried
             and screen["wave"]["stagger"] == split and screen["feedback"]["parent"] == parent
             and len(history) == len(tried) + 1 and history[0]["status"] == "passed"
             and all(row["active"] == parent for row in history))
    for observation, earlier in zip(history[1:], tried, strict=True):
        _require(observation["status"] == "veto" and observation["champion"] == parent
                 and observation["strategy"] == sha(encode(earlier)))
    evolution.validate_screen(screen, plan, archive["champion"], history=history)
    groups, candidates = {}, {}
    for row in screen["rows"]:
        settings = row["plan"]
        key = encode(settings)
        groups.setdefault(key, []).append(row["sample"])
        if "cohort" in settings:
            candidates[key] = settings
    _require(all(len(pair) == 2 for pair in groups.values()))

    def pair(settings):
        first, second = groups[encode(settings)]
        _require(encode(first) != encode(second))
        return first, second

    controls = pair(screen["baseline"])
    ref = controls[0]
    for sample in (*controls, *pair(plan), archive["confirmation"]):
        ttft_policy.check_sample(sample, ref)
    ttft_policy.check_dispatch(archive["confirmation"], plan)
    expected = _outputs(ref)
    original = ref["mixed"]["stagger"]["digest"]
    # One change only: the same CUDA layout, column map, burst mode and
    # packing, first without deferral and then with it, repeated twice.
    if len(candidates) != 2 or {p["packed"] for p in candidates.values()} != {0, 1}:
        return None
    changed = set()
    for candidate in candidates.values():
        anchor = {k: v for k, v in candidate.items() if k != "cohort"}
        for sample in pair(anchor):
            ttft_policy.check_sample(sample, ref)
        for sample in pair(candidate):
            panel = sample["mixed"]
            point = panel["stagger"]
            if (_outputs(sample) != expected or point["digest"] == original
                    or not ttft_policy.stagger_active(candidate, sample)):
                return None
            changed.add(point["digest"])
    if len(changed) != 1:
        return None
    return expected, original, changed.pop()


def _study(folder, study, digest):
    trials, pins, scope = study["trials"], study["transfers"], study["scope"]
    files = load_advice._BUNDLES[:len(trials)]
    _require(len(files) == len(trials) == len(study["attempts"]) + 1
             and set(pins) == {*files, "audit.json"}
             and not any((folder / name).exists() or (folder / name).is_symlink()
                         for name in load_advice._BUNDLES[len(files):]))
    audit = generation_bundle._read(folder / "audit.json")
    _require(sha(audit) == pins["audit.json"])
    restart = json.loads(audit, object_pairs_hook=paired_watch._unique_pairs)
    _require(restart["trials"] == len(trials) and restart["restart"]["event"] == trials[-1]["event"]
             and restart["restart"]["active"] == trials[-1]["active"])
    if len(trials) < 3 or any(t["status"] != "veto" for t in trials[1:]):
        return None
    runtime = scope["runtime"]
    if runtime.get("stagger_dispatch") != wave_policy.STAGGER:
        return None
    split = runtime["stagger_prefix"]
    _require(type(split) is int and split in wave_policy.PREFIXES)
    previous, tried, results = {}, [], []
    for i, (trial, name) in enumerate(zip(trials, files, strict=True)):
        archive = load_advice._receipt(folder / name, pins[name], previous, trial)
        if not i:
            _require(encode(archive["scope"]) == encode(scope))
            continue
        child, plan = archive["scope"], trial["strategy"]
        attempt = study["attempts"][i-1]
        _require(encode(archive["champion"]) == encode(scope)
                 and encode(child["strategy"]) == encode(plan) == encode(attempt["strategy"])
                 and all(encode(child[k]) == encode(v) for k, v in scope.items()
                         if k not in ("binary", "generated_sha256"))
                 and attempt["probes"] == len(archive["screen"]["rows"])
                 and len(archive["rounds"]) == 2)
        for index, period in enumerate(archive["rounds"]):
            load_advice._events(period, child, index)
            for arm in period["arms"]:
                result = arm["result"]
                _require(result["passed"] is True and result["seed"] == period["seed"]
                         and result["workload_sha256"] == scope["workloads"][index])
        results.append(_screen(archive, plan, trials[0]["event"], tried, split))
        tried.append(plan)
    if None in results or len(set(results)) != 1:
        return None
    return {"source": digest, "split": split, "mismatches": 4 * len(results)}


def derive(path, digest, store):
    """Require the caller's trusted measurement digest. Abstain on contrary evidence."""
    try:
        path = Path(path)
        raw = generation_bundle._read(path)
        profile = load_memory.extract(raw, expected_sha256=digest)
        task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
                "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
        _require(load_memory.proposal(profile, task) is not None)
        advice = _study(path.parent, json.loads(raw), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid stagger receipts") from exc
    if advice is None:
        return None
    wave_policy.check_stagger_feedback(advice, advice["split"], load_memory.compact(profile))
    source = load_memory.store(store, profile)
    _require(encode(load_memory.restore(store, source)) == encode(profile))
    memory = experience.Memory(Path(store) / "load-advice")
    payload = {"advice": advice, "serving_authorized": False}
    key = memory.append(KIND, profile["binding"], payload, dependencies=[source])
    for entry in memory.entries(kind=KIND, scope=profile["binding"]):
        if entry["id"] == key:
            _require(not entry["imported"] and entry["dependencies"] == [source]
                     and encode(entry["payload"]) == encode(payload))
            return entry["payload"]["advice"]
    raise ValueError("missing local stagger feedback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256, args.store)).decode())


if __name__ == "__main__":
    main()
