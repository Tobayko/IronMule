"""Opt in to retaining one earlier direct probe, with two independently pinned studies.

The current study always gets the first vote. A historical split is eligible
only when both earlier orders supported it and the new HTTP trace still
contains it. This suggestion cannot change a serving decision.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ironmule import experience, load_memory
from ironmule._experience_store import DB, encode

from . import generation_bundle, load_advice, paired_35b, paired_watch


def _read(path, digest):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    if load_memory.proposal(profile, task) is None:
        raise ValueError("incompatible model or workloads")
    study = json.loads(raw)
    try:
        profile["stagger"] = load_advice._observations(path.parent, study)
    except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, OSError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid stagger receipts") from exc
    load_memory.compact(profile)  # validate all groups before either study enters the local journal
    trials = {trial["event"] for trial in study["trials"]}
    bundles = {pin for name, pin in study["transfers"].items() if name.endswith(".zip")}
    source = study["scope"]["runtime"].get("load_advice", {}).get("source")
    return profile, trials, bundles, source


def _restore(store, latest, prior):
    memory = experience.Memory(Path(store) / "load-advice")
    sources = {p["binding"]["source"] for p in (latest, prior)}
    if (memory.root / DB).is_file():
        for row in memory.entries(kind=load_memory.KIND):
            if row["imported"] and row["scope"].get("source") in sources:
                raise ValueError("imported stagger history")
    # Keep two immutable records. Never persist a combined vote or an activation.
    older = load_memory.store(store, prior)
    newer = load_memory.store(store, latest)
    return load_memory.restore(store, newer), load_memory.restore(store, older)


def _select(latest, prior):
    current = load_memory.fit_stagger(latest)
    if current is not None:
        return current
    earlier = load_memory.fit_stagger(prior)
    if earlier is not None and any(groups == [[earlier, 16 - earlier]] for pair in latest for groups in pair):
        return earlier
    return None


def derive(latest, latest_sha, prior, prior_sha, store):
    """Return one additional direct-probe prefix or None. Both pins are mandatory."""
    if latest_sha == prior_sha:
        raise ValueError("identical study pins")
    new, events, archives, _ = _read(Path(latest), latest_sha)
    old, past_events, past_archives, predecessor = _read(Path(prior), prior_sha)
    if events & past_events or archives & past_archives:
        raise ValueError("overlapping stagger trials")
    if predecessor == latest_sha:
        raise ValueError("reversed study lineage")
    new, old = _restore(store, new, old)
    return _select(new["stagger"], old["stagger"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latest", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(derive(args.latest, args.sha256, args.prior, args.prior_sha256, args.store)).decode())


if __name__ == "__main__":
    main()
