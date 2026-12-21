"""Finish an interrupted local Dream export without re-running or authorizing a trial."""
from __future__ import annotations

import argparse
import fcntl
import hmac
import json
import os
import tempfile
from pathlib import Path

from ironmule import _experience_archive, experience
from ironmule._experience_store import DIGEST, KEY, encode, key_bytes, locked, sha

from . import champion_store
from . import generation_bundle as bundle
from . import generation_history as journal

VERSION = "committed-trial-v1"
PREFIX = "pending-"


def enabled(base):
    runtime = base.get("runtime", {})
    if "trial_proof" not in runtime:
        return False
    if runtime["trial_proof"] != VERSION:
        raise ValueError("unknown trial evidence protocol")
    return True


def validate(base, payload):
    if enabled(base) != ("files" in payload):
        raise ValueError("unexpected or missing trial file binding")
    if "files" in payload:
        proof = payload["files"]
        if (type(proof) is not dict or set(proof) != {"trial", "sha256"}
                or type(proof["trial"]) is not str or not bundle._TRIAL.fullmatch(proof["trial"])
                or type(proof["sha256"]) is not str or not DIGEST.fullmatch(proof["sha256"])):
            raise ValueError("invalid trial file binding")


def capture(folder, scope, passed, *, expected=None):
    """Bind all original inputs, including the six worker reports and actual probe timings."""
    if folder is None or type(passed) is not bool:
        raise ValueError("missing trial evidence")
    trial = folder.name.removeprefix(PREFIX)
    if not bundle._TRIAL.fullmatch(trial):
        raise ValueError("invalid trial number")
    files = bundle._files(scope, passed) - {"after.json"}
    if any(os.path.lexists(folder / name) for name in bundle._ALLOWED - files - {"experience.zip", "after.json"}):
        raise ValueError("unexpected raw trial evidence")
    digests = {}
    for name in sorted(files):
        raw = bundle._read(folder / name, sync=expected is not None)
        if expected is not None:
            value = expected[name]
            if isinstance(value, bytes):
                matches = raw == value
            else:
                matches = encode(json.loads(raw, object_pairs_hook=bundle.paired_watch._unique_pairs)) == encode(value)
            if not matches:
                raise ValueError(f"raw evidence differs from the measured input: {name}")
        digests[name] = sha(raw)
    return {"trial": trial, "sha256": sha(encode(digests))}


def _sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _move(source, target):
    # Called only with the exclusive study lock. Never replace an earlier run.
    if os.path.lexists(target):
        raise FileExistsError(target)
    source.rename(target)
    _sync(target.parent)


def _tag(memory, base, number, before):
    with locked(memory.root):
        key = key_bytes(memory.root)
    return hmac.digest(key, encode([VERSION, base, number, before]), "sha256").hex()


def begin(root, memory, base, number, before):
    """Publish the signed start snapshot before any probe or journal append."""
    from .cuda_dream import _write

    if not bundle._TRIAL.fullmatch(number) or any(root.glob("pending-*")):
        raise ValueError("invalid or overlapping trial")
    if any(p.name.isdigit() and (len(p.name), p.name) >= (len(number), number) for p in root.iterdir()):
        raise ValueError("non-increasing trial number")
    target = root / (PREFIX + number)
    with tempfile.TemporaryDirectory(dir=root) as work:
        source = Path(work) / "trial"
        source.mkdir(mode=0o700)
        _write(source / "before.json", before)
        _write(source / ".entry", {"base": base, "tag": _tag(memory, base, number, before)})
        _sync(source)
        _move(source, target)
    return target


def _entry(folder, memory, expected):
    number = folder.name.removeprefix(PREFIX)
    if not bundle._TRIAL.fullmatch(number) or folder.is_symlink() or not folder.is_dir():
        raise ValueError("unsafe pending trial")
    before = bundle._json(folder / "before.json")
    entry = bundle._json(folder / ".entry")
    if type(entry) is not dict or type(entry.get("base")) is not dict:
        raise ValueError("invalid pending trial entry")
    base = entry["base"]
    if expected is not None and encode(base) != encode(expected):
        raise ValueError("pending trial belongs to another runtime")
    if (not enabled(base) or not (memory.root / KEY).is_file()
            or not hmac.compare_digest(encode(entry), encode({"base": base, "tag": _tag(memory, base, number, before)}))):
        raise ValueError("invalid pending trial identity")
    return number, before, base


def seal(folder, memory, base, history, artifacts, archive, model, calibration, checks, verdict, canary):
    """Match disk to the controller's actual inputs before binding a decision to their bytes."""
    _, before, _ = _entry(folder, memory, base)
    if (before["event"] != history.state.event or before["revision"] != history.state.revision
            or before["active"] != history.state.active):
        raise ValueError("trial start does not match local history")
    expected = {"before.json": before, "model.json": model, "calibration.json": calibration,
                "verification.json": checks, "scope.json": archive["scope"], "archive.json": archive,
                "generated.cu": artifacts["reduction.cu"], "verdict.json": verdict, "canary.json": canary,
                "screen.json": archive.get("screen"), "confirmation.json": archive.get("confirmation"),
                "layout.cuh": artifacts.get("layout.cuh"), "layout-test.json": archive.get("layout_test")}
    for i, period in enumerate(archive["rounds"]):
        for arm in period["arms"]:
            expected[f"{i}-{arm['name']}.json"] = arm
    proof = capture(folder, archive["scope"], verdict["passed"], expected=expected)
    _sync(folder)
    return proof


def _export(memory, path, event):
    # A crash can leave unrelated local observations. Keep them in the database.
    # Export only the independently replayable dependency closure of this decision.
    _experience_archive.save(memory.root, path, backup=False, tip=event)


def _snapshot(h):
    from .generations import _status

    return _status(h, at_ns=h.decisions[h.state.event]["at_ns"])


def _check_files(folder, h):
    decision = h.decisions[h.state.event]
    actual = capture(folder, decision, decision["passed"])
    if encode(actual) != encode(decision["files"]):
        raise ValueError("trial files changed after qualification")


def finish(folder, memory, base, h):
    """Publish a completed round with a single directory rename."""
    from .cuda_dream import _write

    _check_files(folder, h)
    number = h.decisions[h.state.event]["files"]["trial"]
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        staged = Path(work)
        _write(staged / "after.json", _snapshot(h))
        _export(memory, staged / "experience.zip", h.state.event)
        if champion_store.load(memory, base) != h.state:
            raise ValueError("champion changed before publication")
        for name in ("after.json", "experience.zip"):
            _move(staged / name, folder / name)
    _move(folder, folder.with_name(number))


def _compare_export(path, generated):
    """Compare even large local journals in bounded chunks, including any trailing bytes."""
    size = generated.stat().st_size
    with bundle._source(path, 1 << 63) as (existing, length), generated.open("rb") as expected:
        if length != size:
            raise ValueError("existing journal differs from committed state")
        while part := expected.read(1 << 20):
            if existing.read(len(part)) != part:
                raise ValueError("existing journal differs from committed state")
        if existing.read(1):
            raise ValueError("existing journal differs from committed state")


def _stage(root, folder, number, memory, h, work):
    """Reconstruct only a verified local decision, then check its eligibility for transfer."""
    from .cuda_dream import _write
    from .generations import _status

    study = work / "study"
    study.mkdir(mode=0o700)
    latest = study / number
    latest.mkdir(mode=0o700)
    after = latest / "after.json"
    if os.path.lexists(folder / "after.json"):
        if encode(bundle._json(folder / "after.json")) != encode(_snapshot(h)):
            raise ValueError("existing completion differs from committed state")
        after.write_bytes(bundle._read(folder / "after.json"))
    else:
        _write(after, _snapshot(h))
    export = latest / "experience.zip"
    _export(memory, export, h.state.event)
    if os.path.lexists(folder / "experience.zip"):
        _compare_export(folder / "experience.zip", export)

    # A withdrawal or worker failure breaks the portable series. A journal
    # can also grow beyond the transfer budget. Neither changes local truth.
    if (any(d["status"] not in ("passed", "veto") for d in h.decisions.values())
            or export.stat().st_size > bundle._MAX_JOURNAL):
        return latest, False
    _write(study / "status.json", _status(h))
    remaining = bundle._MAX_TOTAL - sum(p.stat().st_size for p in (export, after, study / "status.json"))
    # Only the authenticated branch specifies the complete inventory. Another
    # device can have its own interleaved numbered trials under the same root.
    trials = [d["files"]["trial"] for d in h.decisions.values()]
    if (len(trials) != h.state.revision or trials[-1] != number
            or list(map(int, trials)) != sorted(set(map(int, trials)))):
        raise ValueError("incomplete or ambiguous local trial history")
    for trial, decision in zip(trials, h.decisions.values(), strict=True):
        source = folder if trial == number else root / trial
        if source.is_symlink() or not source.is_dir():
            raise ValueError("missing or unsafe local predecessor")
        dest = study / trial
        if trial != number:
            dest.mkdir(mode=0o700)
        for name in bundle._files(decision, decision["passed"]):
            if trial == number and name == "after.json":
                continue
            raw = bundle._read(source / name)
            remaining -= len(raw)
            if remaining < 0:
                return latest, False
            (dest / name).write_bytes(raw)
    bundle.pack(study, work / "verified.zip")
    return latest, True


def resume(root, memory, expected=None):
    """One recovery consumes this invocation. No compiler, new decision or worker is started."""
    folders = list(root.glob("pending-*"))
    if not folders:
        return None
    if len(folders) != 1:
        raise ValueError("ambiguous pending trials")
    folder, = folders
    number, before, base = _entry(folder, memory, expected)
    h = journal.load(memory, base)
    state = h.state
    decision = h.decisions.get(state.event)
    if state.event == before["event"] and state.revision == before["revision"]:
        # The append, if any, never became a local decision. Keep every raw file.
        result = "interrupted"
    elif (decision is None or state.revision != before["revision"] + 1
          or decision["previous"] != before["event"] or decision["parent"] != before["active"]):
        raise ValueError("pending trial does not follow its recorded predecessor")
    elif decision["status"] == "error":
        result = "failed"
    elif decision["status"] in ("passed", "veto"):
        _check_files(folder, h)
        with tempfile.TemporaryDirectory(dir=root) as work:
            latest, portable = _stage(root, folder, number, memory, h, Path(work))
            if champion_store.load(memory, base) != state:
                raise ValueError("champion changed during recovery")
            _check_files(folder, h)
            for name in ("after.json", "experience.zip"):
                if not os.path.lexists(folder / name):
                    _move(latest / name, folder / name)
        result = "recovered" if portable else "recovered-local"
    else:
        raise ValueError("unsupported pending transition")
    if champion_store.load(memory, base) != state:
        raise ValueError("champion changed before recovery publication")
    _move(folder, root / (number if result in ("recovered", "recovered-local") else result + "-" + number))
    return {"result": result, "trial": number, "revision": state.revision,
            "generation": state.generation, "event": state.event, "active": state.active}


def pack_local(root, memory, destination):
    """Reproduce the current local status on CPU without replacing any operator file."""
    folder = bundle._folders(root)[-1]
    number, _, base = _entry(folder, memory, None)
    h = journal.load(memory, base)
    if (not h.state.event or h.decisions[h.state.event].get("files", {}).get("trial") != number
            or not (folder / "after.json").is_file() or not (folder / "experience.zip").is_file()):
        raise ValueError("latest trial is not the complete committed decision")
    _check_files(folder, h)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        _, portable = _stage(root, folder, number, memory, h, work)
        if not portable or champion_store.load(memory, base) != h.state:
            raise ValueError("cannot export a discontinuous, oversized or changed study")
        artifact = work / "verified.zip"
        digest = sha(bundle._read(artifact, bundle._MAX_TOTAL + (1 << 20)))
        os.link(artifact, destination)
        _sync(destination.parent)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--bundle", type=Path, help="also verify and publish the complete committed series to a new ZIP")
    args = parser.parse_args()
    root = args.study.resolve(strict=True)
    fd = os.open(root / "dream.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = experience.Memory(experience.directory(root))
        result = resume(root, memory) or {"result": "clean"}
        if args.bundle is not None:
            if result["result"] not in ("clean", "recovered"):
                raise ValueError("no complete portable study after interruption")
            result["bundle_sha256"] = pack_local(root, memory, args.bundle)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
