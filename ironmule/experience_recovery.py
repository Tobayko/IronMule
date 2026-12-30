"""Recover an interrupted, local, single-file experience transaction.

Ordinary Memory reads stay read-only. Only a trusted caller with a separately
held checkpoint can request rollback. SQLite first plays its own hot journal
against a private copy. If anything differs, leave the original pair alone.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from pathlib import Path

from . import _experience_store as store

_MAGIC = bytes.fromhex("d9d505f920a163d7")


def _identity(path: Path):
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("unsafe recovery file")
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _rollback(path: Path, origin: str, expected: bytes) -> str:
    with store.database(path, origin, True) as conn:
        if store.encode(store.check(conn, origin)) != expected:
            raise ValueError("rollback differs from the trusted checkpoint")
    return _digest(path)


def recover_interrupted(
    root: Path, checkpoint: dict, *, database_sha256: str | None = None
) -> bool:
    """Return whether SQLite rolled back a hot journal under the directory lock.

    Accept only an interrupted DELETE-mode transaction. Do not repair corruption,
    replace a missing file or move a valid journal back to an older generation.
    The caller must still check its expected tip before using any evidence.
    An interpreter without SQLite's extended error names fails closed.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError("missing recovery directory")
    with store.locked(root):
        if any((root / (store.DB + suffix)).exists() for suffix in ("-wal", "-shm")):
            raise ValueError("unexpected WAL during recovery")
        db = root / store.DB
        log = root / (store.DB + "-journal")
        if not log.exists():
            return False
        key = root / store.KEY
        before = [_identity(p) for p in (db, log, key)]
        origin = store.sha(store.key_bytes(root))
        expected = store.encode(checkpoint)
        if type(checkpoint) is not dict or checkpoint.get("origin") != origin:
            raise ValueError("foreign recovery checkpoint")
        try:
            with store.database(db, origin, False):
                return False
        except ValueError as exc:
            if (
                getattr(exc.__cause__, "sqlite_errorname", None)
                != "SQLITE_READONLY_ROLLBACK"
            ):
                raise
        # IronMule never opens other databases in this transaction. Reject a
        # master-journal trailer before allowing SQLite to operate on a copy.
        with log.open("rb") as handle:
            if (
                handle.read(8) != _MAGIC
                or handle.seek(-8, os.SEEK_END) < 504
                or handle.read(8) == _MAGIC
            ):
                raise ValueError("unsupported rollback journal")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for src in (db, log):
                with src.open("rb") as inp, (Path(tmp) / src.name).open("xb") as out:
                    os.fchmod(out.fileno(), 0o600)
                    shutil.copyfileobj(inp, out, 1024 * 1024)
            digest = _rollback(Path(tmp) / db.name, origin, expected)
        if database_sha256 is not None and digest != database_sha256:
            raise ValueError("recovered database bytes differ")
        if [_identity(p) for p in (db, log, key)] != before:
            raise ValueError("recovery sources changed")
        # No manual renames or unlinking. SQLite owns the atomic recovery and
        # can repeat it after a second outage.
        if _rollback(db, origin, expected) != digest:
            raise ValueError("rollback did not reproduce the verified copy")
        return True
