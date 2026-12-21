"""Propose a late-arrival experiment from an independently replayed 35B study.

The split is the candidate's initial FIFO dispatch. The controls may dispatch
differently. This observation can guide a new probe, never activate a worker.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import load_memory, wave_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle, load_advice, paired_35b, paired_watch, stagger_outcomes


def _require(ok):
    if not ok:
        raise ValueError("unbound join evidence")


def _fit(rows, split, searches):
    """Keep every paired measurement. Abstain on ties or contrary evidence."""
    expected = [(i, j) for i in range(1, searches + 1) for j in (1, 2)]
    _require(encode([(r["attempt"], r["order"]) for r in rows]) == encode(expected))
    partial, full = [], []
    for row in rows:
        # Width 16 has its own faster control. The pooled rate compares
        # complete controls, each including the companion two-request wave.
        delta = row["wave_delta_ms"][0]
        gain = row["pooled_output_gain"]
        if row["dispatch"] == "partial" and delta > 0 and gain < 0:
            partial.append(row)
        elif row["dispatch"] == "full" and delta < 0 and gain > 0:
            full.append(row)
        else:
            return None
    for group in (partial, full):
        if {r["order"] for r in group} != {1, 2} or len({r["attempt"] for r in group}) < 2:
            return None
    if not any(r["groups"] == [[split, 16 - split]] for r in partial):
        return None
    return {"delayed": len(partial), "full": len(full), "split": split}


def _check_panels(folder, study, split):
    """The direct nominations and restart must agree with the sealed archives."""
    trials = study["trials"]
    pins = study["transfers"]
    raw = generation_bundle._read(folder / "audit.json")
    _require(sha(raw) == pins["audit.json"])
    audit = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    _require(audit["trials"] == len(trials) and audit["original_unchanged"] is True
             and audit["restart"]["event"] == trials[-1]["event"]
             and audit["restart"]["active"] == trials[0]["event"])
    _require(not any((folder / n).exists() or (folder / n).is_symlink()
                     for n in load_advice._BUNDLES[len(trials):]))
    previous, digests = {}, set()
    for i, trial in enumerate(trials):
        name = load_advice._BUNDLES[i]
        archive = load_advice._receipt(folder / name, pins[name], previous, trial)
        if not i:
            # stagger_outcomes regrades both G1 controls in every successor.
            # Also reject a broken original qualification of G1 itself.
            for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, paired_watch.ORDERS, strict=True):
                _require(period["seed"] == seed and tuple(a["name"] for a in period["arms"]) == order)
                for arm in period["arms"]:
                    _require(arm["result"]["seed"] == seed)
                    paired_35b.replay(arm["result"])
            continue
        screen = archive["screen"]
        _require(screen["baseline"] != trial["strategy"])
        direct = study["attempts"][i-1]["direct_stagger"]
        for key, plan in (("controls", screen["baseline"]), ("nominated", trial["strategy"])):
            points = [row["sample"]["mixed"]["stagger"] for row in screen["rows"]
                      if encode(row["plan"]) == encode(plan)]
            _require(len(points) == 2 and encode(points) == encode(direct[key]))
        _require(encode(archive["confirmation"]["mixed"]["stagger"]) == encode(direct["confirmation"]))
        for p in (*direct["controls"], *direct["nominated"], direct["confirmation"]):
            _require(type(p["split"]) is int and p["split"] == split and DIGEST.fullmatch(p["digest"]))
            digests.add(p["digest"])
    _require(len(digests) == 1)


def _derive(path, digest):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    _require(load_memory.proposal(profile, task) is not None)
    study = json.loads(raw)
    runtime = study["scope"]["runtime"]
    trials = study["trials"][1:]
    if (runtime.get("stagger_dispatch") != wave_policy.STAGGER_RETRY or "join_dispatch" in runtime
            or "partial_dispatch" in runtime or len(trials) < 2
            or any(t["status"] != "veto" for t in trials)):
        return None
    _require(len(trials) in (2, 3) and len({encode(t["strategy"]) for t in trials}) == len(trials))
    split = runtime["stagger_prefix"]
    _require(digest != runtime["load_advice"]["source"])
    # This reader verifies the raw bundles, task answers, token counts,
    # HTTP order, FIFO telemetry and timing against the same pinned summary.
    report = stagger_outcomes.derive(path, digest)
    _check_panels(path.parent, study, split)
    result = _fit(report["orders"], split, len(trials))
    if result is None:
        return None
    result["source"] = digest
    wave_policy.check_join_advice(result, split, runtime["load_advice"]["source"])
    return result


def derive(path, digest):
    """Return bounded search advice or None. Malformed receipts fail closed."""
    try:
        return _derive(Path(path), digest)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, AttributeError,
            OSError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid join receipts") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256)).decode())


if __name__ == "__main__":
    main()
