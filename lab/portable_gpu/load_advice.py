"""Privately restore a pinned measurement and export only advisory search knobs."""
from __future__ import annotations

import argparse
import json
import stat
import zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from ironmule import load_memory
from ironmule._experience_store import encode, sha

from . import arrival_watch, generation_bundle, paired_35b, paired_watch

_BUNDLES = ("g1.zip", "g2.zip", "retry.zip", "last.zip")


def _require(ok):
    if not ok:
        raise ValueError("unbound stagger evidence")


def _receipt(path, checksum, previous, trial):
    """Hash the exact input before reading bounded JSON members. Never extract or import."""
    data = generation_bundle._read(path, generation_bundle._MAX_TOTAL)
    _require(sha(data) == checksum)
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        _require(not archive.comment and len(set(names)) == len(names))
        remaining = generation_bundle._MAX_TOTAL
        for info in archive.infolist():
            _require(info.filename == info.orig_filename and not (info.flag_bits or info.extra or info.comment)
                     and info.compress_type == ZIP_DEFLATED and info.external_attr >> 16 == (stat.S_IFREG | 0o600)
                     and 0 < info.file_size <= min(remaining, generation_bundle._limit(info.filename)))
            remaining -= info.file_size
        paths = sorted((n for n in names if n.endswith("/archive.json")), key=lambda n: int(n.split("/")[0]))
        _require(len(paths) == len(previous) + 1 and paths[:-1] == list(previous))
        for name, digest in previous.items():
            _require(sha(archive.read(name)) == digest)
        name = paths[-1]
        after = json.loads(archive.read(name.replace("/archive.json", "/after.json")),
                           object_pairs_hook=paired_watch._unique_pairs)
        _require(after["event"] == trial["event"] and after["active"] == trial["active"])
        raw = archive.read(name)
        previous[name] = sha(raw)
        return json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)


def _events(period, scope, index):
    """Recover the new FIFO entries of B's 16-request quality wave, never the copy warmup."""
    seed = paired_35b.SEEDS[index]
    arms = period["arms"]
    _require(type(period["seed"]) is int and period["seed"] == seed
             and tuple(a["name"] for a in arms) == paired_watch.ORDERS[index])
    result = next(a["result"] for a in arms if a["name"] == "B")
    waves = result["quality_waves"]
    _require(result["passed"] is True and type(result["seed"]) is int and result["seed"] == seed
             and result["workload_sha256"] == scope["workloads"][index]
             and all(type(w["width"]) is int and type(w["requests"]) is list for w in waves)
             and [w["width"] for w in waves] == [16, 2] and [len(w["requests"]) for w in waves] == [16, 2])
    before, after = result["copy_waves"][-1]["worker"], waves[0]["worker"]
    plan = scope["strategy"]
    for state in (before, after):
        arrival_watch.snapshot(state, scope, plan, state["requests"]["completed"])
    missed = 16 - (after["prefill"]["prompts"] - before["prefill"]["prompts"])
    _require(0 <= missed <= 16)
    arrival_watch.wave(before, after, plan, 16, missed, elapsed_s=waves[0]["elapsed_s"], scope=scope)
    count = after["arrivals"]["groups"] - before["arrivals"]["groups"]
    return after["arrivals"]["events"][-count:]


def _crosscheck(folder, study, rows):
    """Side reports can veto the result but cannot supply an observation."""
    timelines, mixed = folder / "timelines.json", folder / "mixed.json"
    _require(timelines.exists() or mixed.exists())
    if timelines.exists():
        report = generation_bundle._json(timelines)
        _require(report["observed_only"] is True and report["serving_authorized"] is False)
        waves = [w for w in report["waves"] if w["width"] == 16]
        for wave, ((i, order), events) in zip(waves, rows.items(), strict=True):
            _require(encode([wave["attempt"], wave["order"], wave["width"]]) == encode([i, order, 16]))
            for group, receipt in zip(wave["groups"], events, strict=True):
                _require(encode([group["initial_sent"], group["consumers"], group["streamed"]])
                         == encode([receipt["dispatch"]["consumers"]]*2 + [receipt["streamed"]]))
    if mixed.exists():
        report = generation_bundle._json(mixed)
        _require(report["diagnostic_only"] is True and report["serving_authorized"] is False
                 and len(report["trials"]) == len(study["trials"]))
        for (i, order), events in rows.items():
            trial = report["trials"][i]
            row = trial["orders"][order - 1]
            wave = row["arms"]["B"]["waves"][0]
            _require(trial["trial"] == i + 1 and trial["input_sha256"] == study["transfers"][_BUNDLES[i]]
                     and len(trial["orders"]) == 2 and row["matched"] is True and wave["width"] == 16
                     and row["seed"] == paired_35b.SEEDS[order - 1]
                     and tuple(row["order"]) == paired_watch.ORDERS[order - 1])
            expected = [{k: v for k, v in e.items() if k not in ("capacity", "drain_gaps_us")} for e in events]
            _require(encode(wave["fifo"]["events"]) == encode(expected))


def _check_recovery(archive, trial, raw, history):
    """Rebuild the live verdict before reusing a recovery study, even for search only."""
    from . import early_history

    early_history._verdict(archive, trial, raw, history)
    if "late_pair_dispatch" in archive["scope"]["runtime"] and archive["scope"].get("strategy"):
        receipts = history[-1]["late_pair_orders"]
        for expected, order in zip(receipts, raw["orders"], strict=True):
            reported = order["arrivals"]["B"]["4"]
            _require(encode(expected) == encode({k: v for k, v in reported.items() if k.startswith("late_pair_")}))


def _is_recovery(study):
    return bool({"late_pair_dispatch", "packet_dispatch", "narrow_advice"}.intersection(study["scope"]["runtime"]))


def _observations(folder, study):
    trials = study["trials"]
    files = _BUNDLES[:len(trials)]
    pins = study["transfers"]
    _require(set(pins) == {*files, "audit.json"} and len(study["attempts"]) == len(trials) - 1
             and sha(generation_bundle._read(folder / "audit.json")) == pins["audit.json"])
    previous, rows, history = {}, {}, []
    for i, (trial, name) in enumerate(zip(trials, files, strict=True)):
        archive = _receipt(folder / name, pins[name], previous, trial)
        scope = archive["scope"]
        if _is_recovery(study):
            _check_recovery(archive, trial, study["raw_recalculation"][i], history)
        if not i:
            _require(encode(scope) == encode(study["scope"]))
            continue
        _require(encode(archive["champion"]) == encode(study["scope"]) and len(archive["rounds"]) == 2
                 and encode(scope["strategy"]) == encode(trial["strategy"]) == encode(study["attempts"][i-1]["strategy"])
                 and all(encode(scope[k]) == encode(v) for k, v in study["scope"].items()
                         if k not in ("binary", "generated_sha256")))
        for index, period in enumerate(archive["rounds"]):
            rows[i, index + 1] = _events(period, scope, index)
    _crosscheck(folder, study, rows)

    def split(events):
        return [[e["depth"] + e["joined"] + e["drained"], e["streamed"]] for e in events]

    return [[split(rows[i, 1]), split(rows[i, 2])] for i in range(1, len(trials))]


def derive(path, digest, store, *, stagger=False):
    raw = generation_bundle._read(path)
    profile = load_memory.extract(raw, expected_sha256=digest)
    task = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}
    if load_memory.proposal(profile, task) is None:
        raise ValueError("incompatible workload for load advice")
    study = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
    if stagger or _is_recovery(study):
        try:
            observations = _observations(path.parent, study)
            if stagger:
                profile["stagger"] = observations
        except (BadZipFile, zlib.error, KeyError, TypeError, IndexError, OSError, RecursionError, OverflowError) as exc:
            raise ValueError("invalid stagger receipts") from exc
    key = load_memory.store(store, profile)
    restored = load_memory.restore(store, key)
    return load_memory.fit_stagger(restored["stagger"]) if stagger else load_memory.compact(restored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--stagger", action="store_true", help="print a direct probe prefix or null if unsupported")
    args = parser.parse_args()
    print(encode(derive(args.measurement, args.sha256, args.store, stagger=args.stagger)).decode())


if __name__ == "__main__":
    main()
