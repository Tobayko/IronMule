"""Reopen a completed CUDA Dream trial and inject faults into a private copy."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, KEY, encode, key_bytes, locked, sha

from . import cuda_dream, paired_watch, reduction_session, service_records, trial_worker


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _exercise(args, memory, scope, chosen, snapshot):
    """Restart real workers on the measuring host. Only the copy is withdrawn."""
    class InjectedFailure(Exception):
        pass

    def identity():
        return {**cuda_dream._scope(args), "shape": scope["shape"],
                "generated_sha256": sha((args.run / "generated.cu").read_bytes()),
                "binary": cuda_dream._binary(args.build)}

    def serve():
        return reduction_session.serving(memory, scope, args.model, args.run.parent / "service",
                                         identity=identity, timeout=600)

    _require(scope == identity(), "source or runtime mismatch before worker restart")
    results = {}
    if chosen:
        try:
            with serve() as (url, active):
                _require(active == chosen, "restart canary rejected the measured candidate")
                state = trial_worker.snapshot(url)
                count = 2 if scope["runtime"].get("group_equal_prompts") else 1
                paired_watch.check_worker(state, scope, "B", count)
                results["candidate"] = state
                raise InjectedFailure()
        except InjectedFailure:
            pass
        _require(reduction_session.selected(memory, scope) is None, "injected failure failed to withdraw")
        _require(reduction_session.withdrawn(memory, scope, chosen), "missing withdrawal marker")
        memory.restore(snapshot)
        _require(reduction_session.selected(memory, scope) is None, "rollback lost after stale restore")
        results["injected_failure"] = "managed session exception on copy"
    with serve() as (url, active):
        _require(active is None, "expected reference worker")
        reduction_session.warmup(url, time.monotonic() + 90)
        state = trial_worker.snapshot(url)
        paired_watch.check_worker(state, scope, "A", 1)
        _require(scope == identity() and state["fallback"] == 0 and state["compact"] == 0,
                 "unexpected reference dispatch or changed machine")
        results["reference"] = state
    return results


def audit(args):
    folder = args.run.resolve(strict=True)
    root = experience.directory(folder.parent)
    archive_path = folder / "archive.json"
    archive = json.loads(archive_path.read_bytes())
    scope = archive["scope"]
    identity = cuda_dream._scope(args)
    _require(all(scope[k] == v for k, v in identity.items())
             and cuda_dream._binary(args.build) == scope["binary"], "worker identity changed")
    verdict = reduction_session.watch(archive)
    _require(verdict == json.loads((folder / "verdict.json").read_bytes()), "verdict mismatch")
    report = {"verified_runtime": True, "replayed": verdict["status"], "archive_sha256": sha(archive_path.read_bytes())}
    with tempfile.TemporaryDirectory() as work:
        private = Path(work) / "journal"
        private.mkdir(mode=0o700)
        # Work only on a consistent snapshot. Keep the local key and activation
        # pointer in the private temporary directory and out of the report.
        original = experience.Memory(root)
        backup = original.backup(Path(work) / "recovery.zip")
        seal = "reduction-" + sha(encode(scope)) + ".seal"
        with locked(root):
            with (private / KEY).open("xb") as out:
                os.fchmod(out.fileno(), 0o600)
                out.write(key_bytes(root))
            if (root / seal).is_file() and not (root / seal).is_symlink():
                (private / seal).write_bytes((root / seal).read_bytes())
            for marker in root.glob("withdrawn-*.seal"):
                (private / marker.name).touch(mode=0o600)
        memory = experience.Memory(private)
        memory.restore(backup)
        info = memory.verify()
        report.update(entries=info["entries"], artifacts=info["artifacts"])
        decisions = [row for row in memory.entries(kind=reduction_session.DECISION, scope=scope)
                     if not row["imported"] and row["artifacts"].get("trial.json") == sha(encode(archive))]
        _require(len(decisions) == 1, "archive has no unique local decision")
        chosen = reduction_session.selected(memory, scope)
        key = decisions[0]["id"]
        withdrawn = reduction_session.withdrawn(memory, scope, key) or any(
            key in r["dependencies"] for r in memory.entries(kind=reduction_session.REVOKE) if not r["imported"])
        expected = key if verdict["passed"] and not withdrawn else None
        _require(chosen == expected, "restart selection changed")
        report.update(active_after_restart=bool(chosen), withdrawn=withdrawn)
        records = service_records.report(memory)
        report["record_groups"] = len(records["groups"])
        calibration = [r["id"] for r in memory.entries(kind=cuda_dream.CALIBRATION, scope=identity)
                       if not r["imported"]][-1]
        _, proposal = cuda_dream._plan(memory, identity, calibration)
        report.update(previous=scope["shape"], next_proposal=proposal["shape"], training_rows=proposal["training_rows"],
                      previous_arm=proposal["replay"]["%dx%d" % tuple(scope["shape"])])
        changed = {**identity, "hardware": dict(identity["hardware"], device_sha256="0" * 64)}
        _require(reduction_session.selected(memory, {**scope, **changed}) is None, "foreign device selected")
        try:
            cuda_dream._plan(memory, changed, calibration)
        except ValueError as exc:
            if "no measurements" not in str(exc):
                raise
        else:
            raise ValueError("foreign device inherited local calibration")
        report["simulated_device_change"] = "no selection or local calibration"
        before = memory.verify()
        snapshot = memory.backup(Path(work) / "before-damage.zip")
        with closing(sqlite3.connect(private / DB)) as db, db:
            db.execute("UPDATE blobs SET data = zeroblob(length(data))")
        try:
            memory.verify()
        except ValueError:
            pass
        else:
            raise ValueError("damaged journal accepted")
        _require(reduction_session.selected(memory, scope) is None, "corruption authorized a worker")
        memory.restore(snapshot)
        _require(memory.verify() == before and reduction_session.selected(memory, scope) == chosen, "restore failed")
        report["fault_injection"] = "rejected altered artifacts and recovered verified journal"
        other = experience.Memory(Path(work) / "other")
        count = other.import_file(folder / "experience.zip")
        _require(count > 0 and all(row["imported"] for row in other.entries())
                 and reduction_session.selected(other, scope) is None, "import authorized a worker")
        report["portable_import"] = "diagnostic only"
        if getattr(args, "exercise_worker", False):
            report["worker_check"] = _exercise(args, memory, scope, chosen, snapshot)
        if chosen and not getattr(args, "exercise_worker", False):
            reduction_session.rollback(memory, scope, chosen, "audit")
            memory.restore(snapshot)
            _require(reduction_session.selected(memory, scope) is None, "restore revived a withdrawal")
        if chosen:
            report["withdrawal"] = "survived restore"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bindings", "build", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--group-equal-prompts", action="store_true")
    parser.add_argument("--exercise-worker", action="store_true",
                        help="restart real workers and inject a session failure on the journal copy")
    args = parser.parse_args()
    os.environ.update(cuda_dream.ENV, IRONMULE_TRIAL_GROUP_PREFILL=str(int(args.group_equal_prompts)),
                      IRONMULE_GGML_BINDINGS=str(args.bindings.resolve()),
                      LLAMA_CPP_LIB_PATH=str((args.build / "bin").resolve()))
    print(json.dumps(audit(args), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
