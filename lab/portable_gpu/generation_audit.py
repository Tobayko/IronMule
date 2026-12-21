"""Audit recovery and optional real worker rollback on a private journal copy."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, KEY, key_bytes, locked

from . import champion_store, cuda_dream, generations
from . import generation_history as journal


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _reject(memory, base, reason):
    try:
        journal.load(memory, base)
    except ValueError:
        return
    raise ValueError(reason)


def _copy(live, root, base):
    backup = live.backup(root / "before.zip")
    private = experience.Memory(root / "private")
    private.root.mkdir(mode=0o700)
    with locked(live.root):
        with (private.root / KEY).open("xb") as target:
            os.fchmod(target.fileno(), 0o600)
            target.write(key_bytes(live.root))
        pointer = champion_store._location(live, base)
        for source in (pointer, champion_store._receipt(pointer)):
            with (private.root / source.name).open("xb") as target:
                os.fchmod(target.fileno(), 0o600)
                target.write(champion_store._private(source))
        for marker in live.root.glob("withdrawn-*.seal"):
            (private.root / marker.name).touch(mode=0o600)
    private.restore(backup)
    return private, backup


def _rollback(args, memory, base, before, state):
    class SessionFailure(Exception):
        pass

    if not state.active:
        raise ValueError("the worker rollback audit requires a local champion")
    report = {}
    winner = journal.load(memory, base).decisions[state.active]
    try:
        with generations.serving(args, memory, base) as (_, active, snapshot):
            _check(active == state, "expected the current qualified champion")
            report["champion"] = snapshot
            raise SessionFailure()
    except SessionFailure:
        pass
    after = journal.load(memory, base)
    _check(after.state.active == winner["parent"] and after.state.generation + 1 == state.generation,
           "rollback did not restore the immediate parent")
    report["after"] = asdict(after.state)
    post = memory.backup(before.with_name("after.zip"))
    memory.restore(before)
    _reject(memory, base, "pre-withdrawal backup undid a withdrawal")
    memory.restore(post)
    with generations.serving(args, memory, base) as (_, parent, snapshot):
        _check(parent == after.state, "rollback parent failed to requalify")
        report["restored"] = snapshot
    return dict(report, stale_restore="blocked", failure="injected managed session exception")


def audit(args):
    live = experience.Memory(experience.directory(args.state))
    base = generations.binding(args)
    h = journal.load(live, base)
    if not h.trials:
        raise ValueError("no local trials for this scope")
    report = {"restart": generations._status(h), "trials": len(h.trials)}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        memory, backup = _copy(live, root, base)
        _check(journal.load(memory, base) == h, "recovery changed the learned state")
        receipt = champion_store._receipt(champion_store._location(memory, base))
        saved = receipt.rename(root / "saved.revision")
        _reject(memory, base, "missing private revision did not block activation")
        _check(not receipt.exists(), "missing revision was silently recreated")
        saved.rename(receipt)
        _check(champion_store.load(memory, base) == h.state, "revision recovery changed the pointer")
        report["missing_revision"] = "blocked"
        changed = dict(base, hardware=dict(base["hardware"], device_sha256="0" * 64))
        _check(not journal.load(memory, changed).trials, "device change inherited a local trial")
        report["changed_device_digest"] = "isolated"
        foreign = experience.Memory(root / "foreign")
        count = foreign.import_file(memory.export(root / "portable.zip"))
        _check(count > 0 and not journal.load(foreign, base).trials, "import authorized local replay")
        report["portable_entries"] = count
        with closing(sqlite3.connect(memory.root / DB)) as db, db:
            changed = db.execute("UPDATE blobs SET data = zeroblob(length(data))").rowcount
        _check(changed > 0, "missing trial artifacts")
        _reject(memory, base, "corruption did not block selection")
        memory.restore(backup)
        _check(journal.load(memory, base) == h, "verified recovery did not restore decisions")
        report["damaged_artifacts"] = changed
        if args.exercise_worker:
            report["worker"] = _rollback(args, memory, base, backup, h.state)
    _check(generations.binding(args) == base and journal.load(live, base) == h, "original state changed")
    return dict(report, original_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bindings", "build", "state"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--exercise-worker", action="store_true")
    parser.add_argument("--prior-study", type=Path)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--four-study", type=Path)
    parser.add_argument("--four-sha256")
    args = parser.parse_args()
    os.environ.update(cuda_dream.ENV, IRONMULE_TRIAL_GROUP_PREFILL="1",
                      IRONMULE_GGML_BINDINGS=str(args.bindings.resolve()),
                      LLAMA_CPP_LIB_PATH=str((args.build / "bin").resolve()))
    with (args.state / "dream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(audit(args), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
