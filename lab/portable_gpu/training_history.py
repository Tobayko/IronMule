"""Reproduce the CPU training comparison from independently pinned A6000 studies.

All transfers stay data. This offline experiment can neither run an arm nor
write to the serving journal. A trusted index binds the chronological split.
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

from ironmule import experience, reduction_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import (
    generation_bundle,
    generation_history,
    kernel_prior,
    load_advice,
    local_shape_learning,
    paired_35b,
    paired_watch,
    repeat_learning,
)

TRAIN = ("cuda", "pair", "dual", "adaptive", "stagger-retry", "retained", "join", "fifo")
TEST = ("tail", "early", "odd")
DIRECT = TRAIN[4:] + TEST
KIND = "training.a6000.offline.v1"


def _require(ok, label):
    if not ok:
        raise ValueError(f"unverified training input ({label})")


def _json(raw):
    def invalid(_value):
        raise ValueError("nonfinite study value")

    return json.loads(raw, object_pairs_hook=paired_watch._unique_pairs, parse_constant=invalid)


def _identity(study, count=4):
    scope = study["scope"]
    hardware = scope["hardware"]
    device = hardware["device_sha256"]
    _require(hardware["gpu"] == "NVIDIA RTX A6000" and hardware["cc"] == "8.6"
             and type(device) is str and DIGEST.fullmatch(device)
             and scope["model"] == paired_watch.MODEL and scope["gguf_sha256"] == paired_watch.MODEL_SHA256
             and scope["workloads"] == [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]
             and scope["runtime"]["training"] == generation_history.TRAINING, "hardware, model or workload")
    _require(study["audit_verified"] is study["rollback_verified"] is True
             and study["serving_authorized"] is study["import_authorized"] is False
             and study["promotions"] == 1 and len(study["trials"]) == len(study["raw_recalculation"]) == count
             and len({row["event"] for row in study["trials"]}) == count, "incomplete study")
    return device


def _fit_matches(model, grids):
    weights, fit = reduction_policy._fit(grids)
    close = generation_history._close
    _require(all(encode(model[k]) == encode(fit[k]) for k in ("version", "training_rows"))
             and close(model["mean_squared_error"], fit["mean_squared_error"])
             and len(model["weights"]) == len(weights)
             and all(close(a, b) for a, b in zip(model["weights"], weights, strict=True)), "original fit")


def _verify_trial(study, i, archive, after, verdict, model):
    trial, raw = study["trials"][i], study["raw_recalculation"][i]
    winner = study["reported_winner"]
    parent = winner if i else None
    status = "veto" if i else "passed"
    _require(trial["status"] == verdict["status"] == status and raw["qualified"] is verdict["passed"] is (i == 0)
             and trial["parent"] == model["parent"] == parent and after["revision"] == i + 1
             and trial["event"] == after["event"] == raw["decision"]
             and trial["active"] == after["active"] == raw["retained"] == winner == study["trials"][0]["event"]
             and raw["matched"] is True and raw["correct"] == 636 and raw["quality_correct"] == 108
             and 0 < raw["max_perplexity_ratio_upper"] <= 1.005, "decision or accuracy")
    _require(encode(archive["champion"]) == encode(study["scope"] if i else None)
             and all(encode(archive["scope"][k]) == encode(study["scope"][k])
                     for k in ("hardware", "runtime", "model", "gguf_sha256", "workloads", "shape"))
             and model["shape"] == archive["scope"]["shape"] == trial["shape"] == [256, 64], "wrong parent")
    for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, paired_watch.ORDERS, strict=True):
        _require(period["seed"] == seed and tuple(a["name"] for a in period["arms"]) == order
                 and all(a["result"]["passed"] is True and a["result"]["seed"] == seed
                         and a["result"]["workload_sha256"] == paired_35b.workload_digest(seed)
                         for a in period["arms"]), "missing control")
    if i:
        _require(encode(model["strategy"]) == encode(trial["strategy"]) == encode(archive["scope"]["strategy"]),
                 "strategy mismatch")


def _read_study(folder, digest, *, direct, count=4):
    raw = generation_bundle._read(folder / "measurement.json")
    _require(sha(raw) == digest, "study digest")
    study = _json(raw)
    device = _identity(study, count)
    bundles = load_advice._BUNDLES[:count]
    pins = study["transfers"]
    _require(set(pins) == {*bundles, "audit.json"}, "transfers")
    audit = generation_bundle._read(folder / "audit.json")
    _require(sha(audit) == pins["audit.json"] and _json(audit)["original_unchanged"] is True, "audit")
    previous, grids, probes, stamps = {}, [], [], []
    for i, name in enumerate(bundles):
        # The transfer for each round includes the entire earlier history.
        # Authenticate the chain but count only the newly added directory.
        path = folder / name
        archive = load_advice._receipt(path, pins[name], previous, study["trials"][i])
        prefix = next(reversed(previous)).split("/")[0]
        stamps.append(int(prefix))
        data = generation_bundle._read(path, generation_bundle._MAX_TOTAL)
        _require(sha(data) == pins[name], "transfer changed")
        with ZipFile(BytesIO(data)) as z:
            def read(stem, bundle=z, root=prefix):
                return _json(bundle.read(f"{root}/{stem}.json"))

            model = read("model")
            _verify_trial(study, i, archive, read("after"), read("verdict"), model)
            calibration = read("calibration")
            _require(encode(calibration["oracle"]) == encode({"matched": 720, "fallback_batches": 54})
                     and encode(read("verification")["oracle"]) == encode(generation_history.ORACLE),
                     "numerical oracle")
            grids.append(calibration["timings"])
            _fit_matches(model, grids)
            if i and direct:
                screen = read("screen")
                _require(encode(screen) == encode(model["screen"]), "direct probe binding")
                probes.append(repeat_learning.extract(screen, study["scope"]))
    return device, stamps, grids, probes


def _split(rows):
    _require(len(rows) == len(TRAIN + TEST) and len({r[0] for r in rows}) == len(rows), "host overlap")
    stamps = [stamp for _, times, _, _ in rows for stamp in times]
    _require(len(stamps) == len(rows) * 4 and all(type(t) is int and t > 0 for t in stamps)
             and stamps == sorted(set(stamps)), "duplicate or out-of-order trial")
    grids = [row[2] for row in rows]
    probes = [row[3] for row in rows if row[3]]
    _require([len(row[3]) for row in rows] == [0] * 4 + [3] * len(DIRECT), "direct coverage")
    return (grids[:-len(TEST)], grids[-len(TEST):]), (probes[:-len(TEST)], probes[-len(TEST):])


def _save(store, source, report, *, restart):
    """Advisory checkpoint in a separate namespace. Drift never overwrites an earlier fit."""
    memory = experience.Memory(store / "offline-training")
    if restart:
        _require(memory.root.is_dir(), "missing private training state")
    memory.verify()
    scope = {"inputs_sha256": source, "model": paired_watch.MODEL_SHA256, "protocol": KIND}
    payload = {"report_sha256": sha(encode(report)), "serving_authorized": False, "performance_evidence": False}
    if not restart and not list(memory.entries(kind=KIND, scope=scope)):
        memory.append(KIND, scope, payload, artifacts={"comparison.json": encode(report)})
    memory.verify()
    record, = memory.entries(kind=KIND, scope=scope)
    _require(not record["imported"] and encode(record["payload"]) == encode(payload)
             and memory.read_artifact(record["id"], "comparison.json") == encode(report), "checkpoint drift")
    return report


def _replay(root, index, digest, store, *, restart):
    raw = generation_bundle._read(index, 8192)
    _require(sha(raw) == digest, "untrusted index")
    pins = _json(raw)
    _require(set(pins) == set(TRAIN + TEST) and len(set(pins.values())) == len(pins)
             and all(type(h) is str and DIGEST.fullmatch(h) for h in pins.values()), "index coverage")
    rows = [_read_study(root / f"mixed-{name}" / "analysis", pins[name], direct=name in DIRECT)
            for name in TRAIN + TEST]
    grids, probes = _split(rows)
    report = {"scope": KIND, "inputs": pins, "training": list(TRAIN), "direct_training": list(DIRECT[:-len(TEST)]),
              "held_out": list(TEST), "calibration": kernel_prior.compare(*grids), "repeat": repeat_learning.compare(*probes),
              "serving_authorized": False, "performance_evidence": False, "new_gpu_runs": 0}
    return _save(store, digest, report, restart=restart), rows


@contextmanager
def _exclusive(store):
    """Do not run two training jobs in the same private state directory."""
    import fcntl

    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require(store.absolute() == store.resolve(strict=True), "state symlink")
    fd = os.open(store, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def run(root, index, digest, store, *, restart=False):
    with _exclusive(store):
        return _replay(root, index, digest, store, restart=restart)[0]


def transfer(root, index, digest, store, external, external_digest, *, restart=False):
    """Separate follow-up. Preserve the frozen comparison and recheck all host boundaries."""
    raw = generation_bundle._read(external, 8192)
    _require(sha(raw) == external_digest, "external digest")
    others = _json(raw)
    _require(set(others) == {"a6000-retest", "burst-35b"}, "external test set")
    with _exclusive(store):
        report, rows = _replay(root, index, digest, store, restart=True)
        grids, _ = _split(rows)
        extra = [_read_study(root / name / "analysis", others[name], direct=False, count=count)
                 for name, count in (("a6000-retest", 2), ("burst-35b", 4))]
        times = [t for r in extra for t in r[1]] + [rows[0][1][0]]
        _require(len({r[0] for r in rows + extra}) == len(rows) + len(extra)
                 and all(a < b for a, b in pairwise(times)), "transfer overlap")
        result = local_shape_learning.compare(*grids, [r[2] for r in extra])
        result.update(external_inputs=others, comparison_sha256=sha(encode(report)))
        return _save(store, sha(encode([digest, external_digest])), result, restart=restart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--external", type=Path)
    parser.add_argument("--external-sha256")
    args = parser.parse_args()
    base = args.root, args.index, args.sha256, args.store
    if args.external or args.external_sha256:
        _require(args.external and args.external_sha256, "external file and digest required")
        report = transfer(*base, args.external, args.external_sha256, restart=args.restart)
    else:
        report = run(*base, restart=args.restart)
    print(encode(report).decode())


if __name__ == "__main__":
    main()
