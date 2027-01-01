"""Private persistence for local scheduler decisions.

The key and withdrawal markers live outside the checkpoint directory. A copied
or edited checkpoint conveys no approval. The trust boundary is the local
account, which owns both directories. This is separate from the performance
watcher and never turns a valid file into a passing performance test.
"""
from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
import secrets
import stat

from . import state
from .errors import StateError

FOLDER = "signed-v1"
LIMIT = 16 * 1024 * 1024
_FIELD = "_local_auth"
ERRORS = (OSError, StateError, ValueError, TypeError, RecursionError, OverflowError)


def prepare(folder: Path) -> None:
    """Keep earlier states untouched, including old owner-writable 0755 folders."""
    if folder.name != FOLDER:
        raise StateError("unexpected learning folder")
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise StateError("unsafe learning directory")
    state._ensure_directory(folder)


def _local(path: Path) -> Path:
    return path.parent.with_name(".local-auth")


def _key(path: Path, create: bool) -> bytes:
    prepare(path.parent)
    folder = _local(path)
    key_path = folder / "local.key"
    with state._locked(folder):
        stored = state._read_json(key_path, max_bytes=67)
        if stored is None and create:
            stored = secrets.token_hex(32)
            state._atomic_write(key_path, stored)
        if type(stored) is not str or len(stored) != 64 or any(c not in "0123456789abcdef" for c in stored):
            raise StateError("local learning key unavailable")
        return bytes.fromhex(stored)


def _tags(path: Path, record: dict, decisions, *, create: bool) -> dict:
    key = _key(path, create)

    def tag(kind, payload):
        text = json.dumps(["ironmule.learning/1", str(path.absolute()), kind, payload],
                          sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hmac.digest(key, text.encode(), "sha256").hex()

    observations = tag("observations", {k: v for k, v in record.items() if k not in decisions})
    result = {"observations": observations}
    if decisions:
        # A decision is valid only together with the observations it was signed with.
        result["decision"] = tag("decision", [observations, {k: record[k] for k in decisions if k in record}])
    return result


def seal(path: Path, record: dict, *, decisions=()) -> dict:
    if _FIELD in record:
        raise ValueError("unexpected authentication field")
    return {**record, _FIELD: _tags(path, record, decisions, create=True)}


def verify(path: Path, signed: dict, *, decisions=()) -> tuple[dict, bool]:
    """Return only authenticated fields. Damaged decisions cannot enter the scheduler."""
    tags = signed.get(_FIELD)
    if type(tags) is not dict:
        raise ValueError("missing local checkpoint authentication")
    record = {k: v for k, v in signed.items() if k != _FIELD}
    expected = _tags(path, record, decisions, create=False)

    def valid(name):
        supplied = tags.get(name)
        return (type(supplied) is str and supplied.isascii()
                and hmac.compare_digest(supplied, expected[name]))

    if not valid("observations"):
        raise ValueError("unauthenticated learning state")
    if decisions and not valid("decision"):
        return {k: v for k, v in record.items() if k not in decisions}, False
    return record, True


def read(path: Path) -> dict:
    prepare(path.parent)
    record = state._read_json(path, max_bytes=LIMIT)
    if type(record) is not dict:
        raise StateError("unreadable checkpoint")
    return record


def write(path: Path, signed: dict) -> None:
    prepare(path.parent)
    state._atomic_write(path, signed, compact_limit=LIMIT)


def checkpoint_lock(path: Path):
    prepare(path.parent)
    return state._locked(path.parent)


_HOURLY = ("hour_start_unix", "dream_cpu_ns_hour", "dream_steps_hour", "replay_ns_hour")


def _hourly(counters: dict) -> tuple:
    if (type(counters) is not dict or type(counters.get("hour_start_unix")) not in (int, float)
            or any(type(counters.get(key)) is not int for key in _HOURLY[1:])
            or not all(0 <= counters[key] < 1e30 for key in _HOURLY)):
        raise StateError("invalid hourly learning counters")
    return tuple(counters[key] for key in _HOURLY)


@dataclass(frozen=True)
class CheckpointReceipt:
    digest: str
    paused: bool | None = None
    usage: tuple | None = None

    def restore_usage(self, counters: dict, *, restored: bool) -> None:
        """A missing or stale checkpoint cannot make already spent time available again."""
        if self.usage is None:
            return
        previous = dict(zip(_HOURLY, self.usage))
        if not restored or previous["hour_start_unix"] != counters["hour_start_unix"]:
            counters.update(previous)
        else:
            for key in _HOURLY[1:]:
                counters[key] = max(counters[key], previous[key])


class Superseded(StateError):
    """A second writer advanced this local binding."""


def current_receipt(path: Path) -> CheckpointReceipt | None:
    """Local high-water mark, separate from the replaceable checkpoint. Caller holds checkpoint_lock."""
    folder = _local(path)
    state._ensure_directory(folder)
    signed = state._read_json(folder / f"{path.stem}.current.json", max_bytes=1024)
    if signed is None:
        return None
    if type(signed) is dict:
        record, _ = verify(path, signed)
        digest = record.get("checkpoint")
        if (record.get("schema") == "ironmule.local_current.v1" and type(digest) is str
                and ("paused" not in record or type(record["paused"]) is bool)
                and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
            usage = _hourly(record["usage"]) if "usage" in record else None
            return CheckpointReceipt(digest, record.get("paused"), usage)
    raise StateError("invalid local checkpoint receipt")


def _advance(path: Path, signed: dict, expected: CheckpointReceipt | None,
             next_receipt: CheckpointReceipt) -> CheckpointReceipt:
    """Caller holds checkpoint_lock. A crash between replacements cannot grant a new approval."""
    if current_receipt(path) != expected:
        raise Superseded("another worker advanced this checkpoint")
    head = {"schema": "ironmule.local_current.v1", "checkpoint": next_receipt.digest}
    if next_receipt.paused is not None:
        head["paused"] = next_receipt.paused
    if next_receipt.usage is not None:
        head["usage"] = dict(zip(_HOURLY, next_receipt.usage))
    receipt = seal(path, head)
    write(path, signed)
    state._atomic_write(_local(path) / f"{path.stem}.current.json", receipt)
    return next_receipt


def write_current(path: Path, record: dict, expected: CheckpointReceipt | None) -> CheckpointReceipt:
    if "paused" in record and type(record["paused"]) is not bool:
        raise StateError("invalid pause state")
    signed = seal(path, record)
    head = CheckpointReceipt(signed[_FIELD]["observations"], record.get("paused"))
    with checkpoint_lock(path):
        return _advance(path, signed, expected, head)


def verify_current(path: Path, expected: CheckpointReceipt | None) -> dict:
    signed = read(path)
    record, _ = verify(path, signed)
    if (expected is None or signed[_FIELD]["observations"] != expected.digest
            or record.get("paused") is not expected.paused):
        raise StateError("stale or interrupted learning checkpoint")
    return record


def _reviews(path: Path) -> Path:
    return _local(path) / f"{path.stem}.reviews.json"


def review_counts(path: Path, maximum: int) -> tuple[int, int]:
    """Completed trials and promotions survive a lost or rolled back checkpoint."""
    prepare(path.parent)
    target = _reviews(path)
    state._ensure_directory(target.parent)
    signed = state._read_json(target, max_bytes=1024)
    if signed is None:
        return 0, 0
    if type(signed) is dict:
        record, _ = verify(path, signed)
        used, promoted = record.get("trials"), record.get("promotions")
        if (record.get("schema") == "ironmule.local_reviews.v1"
                and type(used) is int and type(promoted) is int and 0 <= promoted <= used <= maximum):
            return used, promoted
    raise StateError("invalid review counters")


def record_review(path: Path, maximum: int, used: int, promoted: int, *, passed: bool,
                  expected: CheckpointReceipt | None) -> None:
    """Charge before activation. A stale second process cannot spend the same trial."""
    with checkpoint_lock(path):
        if current_receipt(path) != expected:
            raise Superseded("another worker advanced this checkpoint")
        if used >= maximum or review_counts(path, maximum) != (used, promoted):
            raise StateError("review counters changed or exhausted")
        record = {"schema": "ironmule.local_reviews.v1", "trials": used + 1,
                  "promotions": promoted + int(passed)}
        state._atomic_write(_reviews(path), seal(path, record))


def write_reviewed(path: Path, signed: dict, maximum: int,
                   expected: CheckpointReceipt | None) -> CheckpointReceipt:
    """A delayed writer must never replace a checkpoint from a newer review."""
    head = CheckpointReceipt(signed["sha256"], usage=_hourly(signed["counters"]))
    with checkpoint_lock(path):
        if review_counts(path, maximum) != (signed["trials_used"], signed["promotions"]):
            if current_receipt(path) != expected:
                raise Superseded("another worker advanced this checkpoint")
            # Our own asynchronous snapshot may predate a review just charged by this worker.
            raise StateError("checkpoint belongs to an earlier review")
        return _advance(path, signed, expected, head)


def quarantine(path: Path, now: float) -> None:
    try:
        prepare(path.parent)
        state._regular_or_missing(path)
        path.replace(path.with_name(f"{path.name}.rejected-{int(now)}-{secrets.token_hex(4)}"))
    except ERRORS:
        pass  # never move a link, unsafe file or inaccessible state


def marker(path: Path, digest: str) -> Path:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid withdrawal digest")
    return _local(path) / f"{path.stem}.withdrawn-{digest}"


def revoked(path: Path, digest: str) -> bool:
    """Only confirmed absence permits promotion. A broken link also blocks it."""
    try:
        prepare(path.parent)
        target = marker(path, digest)
        state._ensure_directory(target.parent)
        try:
            target.lstat()
        except FileNotFoundError:
            return False
    except ERRORS:
        pass
    return True


def revoke(path: Path, digest: str) -> None:
    """Invalidate even older, correctly signed copies before a delayed writer can run."""
    prepare(path.parent)
    target = marker(path, digest)
    state._ensure_directory(target.parent)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except FileExistsError:
        return  # any directory entry here blocks restoration
    os.close(fd)
    fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
