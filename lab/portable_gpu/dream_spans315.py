"""Authenticated, immutable pieces for local, offline lab recovery.

Keep the old delta decoder bounded. Only one 256 KiB frame is decoded
at once. The trusted caller separately retains both the receipt (seal)
and journal identity. Nothing here opens a serving state for recovery.
"""

import fcntl
import hmac
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from ironmule import _experience_store as store

from . import dream_checkpoint as codec

FRAME = 64 * codec.PAGE
VOLUME = codec.MAX
MAX_VOLUMES = 4
FRAME_LIMIT = FRAME + codec.PAGE
INDEX_LIMIT = 128 * 1024
ZERO = bytes(codec.PAGE)
TAG = b"ironmule.local.study/1\0"


def _need(ok, why="invalid study snapshot"):
    if not ok:
        raise ValueError(why)


def _digest(name):
    return type(name) is str and store.DIGEST.fullmatch(name) is not None


def _private(path):
    info = path.lstat()
    _need(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and info.st_uid == os.geteuid()
        and not info.st_mode & 0o077,
        "unsafe study file",
    )
    return info


def _read(path, cap):
    info = _private(path)
    _need(0 < info.st_size <= cap)
    with path.open("rb") as f:
        _need(os.path.samestat(info, os.fstat(f.fileno())))
        raw = f.read(cap + 1)
    _need(len(raw) == info.st_size)
    return raw


def _atomic(path, raw, directory):
    # Existing immutable pieces are checked by the caller, never replaced.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / "complete"
        with target.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(target, path)
        os.fsync(directory)


def _piece(vault, raw, fd):
    name = store.sha(raw)
    path = vault / name
    if os.path.lexists(path):
        _need(_read(path, len(raw)) == raw, "damaged existing piece")
    else:
        _atomic(path, raw, fd)
    return name


@contextmanager
def _exclusive(root, vault):
    root, vault = Path(root).absolute(), Path(vault).absolute()
    _need(
        root.resolve(strict=True) == root
        and vault.resolve(strict=True) == vault
        and root != vault
        and root not in vault.parents
        and vault not in root.parents,
        "unsafe snapshot directories",
    )
    fd = os.open(vault, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        _need(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "unsafe vault")
        fcntl.flock(fd, fcntl.LOCK_EX)
        with store.locked(root) as directory:
            key = store.key_bytes(root)
            head = vault / "HEAD"
            seal = _read(head, 64).decode("ascii") if os.path.lexists(head) else None
            _need(seal is None or _digest(seal))
            yield root, vault, fd, directory, key, seal
    finally:
        os.close(fd)


def _receipt(vault, key, seal):
    _need(_digest(seal))
    raw = _read(vault / seal, INDEX_LIMIT)
    _need(store.sha(raw) == seal and len(raw) > 32, "wrong study receipt")
    payload = raw[32:]
    _need(
        hmac.compare_digest(raw[:32], hmac.digest(key, TAG + payload, "sha256")),
        "foreign or damaged study receipt",
    )
    data = json.loads(payload)
    _need(store.encode(data) == payload and data["journal"]["origin"] == store.sha(key))
    size, spans = data["bytes"], data["volumes"]
    _need(
        type(size) is int
        and 0 < size <= MAX_VOLUMES * VOLUME
        and size % codec.PAGE == 0
        and (data["previous"] is None or _digest(data["previous"]))
        and _digest(data["image"])
        and len(spans) == (size + VOLUME - 1) // VOLUME
    )
    for offset, volume in zip(range(0, size, VOLUME), spans, strict=True):
        length = min(size - offset, VOLUME)
        _need(
            len(volume) == (length + FRAME - 1) // FRAME and all(map(_digest, volume))
        )
    return data


def _stream(vault, data, write):
    image = sha256()
    remaining = data["bytes"]
    for volume in data["volumes"]:
        for name in volume:
            compressed = _read(vault / name, FRAME_LIMIT)
            _need(store.sha(compressed) == name, "damaged study frame")
            # Check the directory length before permitting decoder allocation.
            size = min(FRAME, remaining)
            _need(
                len(compressed) >= codec.HEADER.size
                and codec.HEADER.unpack_from(compressed)[1] == size
            )
            frame = codec.restore(ZERO, compressed)
            _need(len(frame) == size)
            image.update(frame)
            write(frame)
            remaining -= size
    _need(remaining == 0 and image.hexdigest() == data["image"], "incomplete image")


def _pack(path, vault, fd):
    info = _private(path)
    size = info.st_size
    _need(0 < size <= MAX_VOLUMES * VOLUME and size % codec.PAGE == 0)
    image = sha256()
    volumes = []
    with path.open("rb") as f:
        _need(os.path.samestat(info, os.fstat(f.fileno())))
        for offset in range(0, size, FRAME):
            if offset % VOLUME == 0:
                volumes.append([])
            frame = f.read(FRAME)
            _need(len(frame) == min(FRAME, size - offset))
            image.update(frame)
            raw = codec.pack(ZERO, frame)
            _need(len(raw) <= FRAME_LIMIT)
            volumes[-1].append(_piece(vault, raw, fd))
        _need(f.read(1) == b"")
    return {"bytes": size, "volumes": volumes, "image": image.hexdigest()}


def _matches(journal, expected):
    _need(
        store.encode(journal) == store.encode(expected) and journal["entries"] > 0,
        "unexpected study journal",
    )


def checkpoint(journal_dir, vault_dir, *, previous, expected):
    """Seal the checked database only if it extends the witnessed prefix."""
    with _exclusive(journal_dir, vault_dir) as (root, vault, fd, _, key, current):
        path = root / store.DB
        _private(path)
        for suffix in ("-wal", "-journal", "-shm"):
            _need(not os.path.lexists(root / (store.DB + suffix)), "unsettled SQLite")
        # A missing pointer after an initial crash or deletion is ambiguous.
        # Bootstrap into a new empty directory instead of blessing old pieces.
        if current is None:
            _need(previous is None and not any(vault.iterdir()), "missing study anchor")
        prior = _receipt(vault, key, current) if current else None
        retry = current != previous
        if retry:
            _need(prior and prior["previous"] == previous, "stale predecessor")
            _matches(prior["journal"], expected)
        if prior:
            _stream(vault, prior, lambda data: None)
        origin = store.sha(key)
        with store.database(path, origin, False) as db:
            journal = store.check(db, origin)
            _matches(journal, expected)
            if prior and not retry:
                parent = prior["journal"]
                prefix = db.execute(
                    "SELECT chain FROM records WHERE seq=?", (parent["entries"],)
                ).fetchone()
                _need(
                    journal["entries"] > parent["entries"]
                    and prefix == (parent["head"],),
                    "fork or duplicate study",
                )
            data = _pack(path, vault, fd)
        data.update(previous=previous, journal=journal)
        payload = store.encode(data)
        raw = hmac.digest(key, TAG + payload, "sha256") + payload
        _need(len(raw) <= INDEX_LIMIT)
        if retry:
            _need(store.sha(raw) == current, "different retried image")
            return current
        seal = _piece(vault, raw, fd)
        _stream(vault, _receipt(vault, key, seal), lambda data: None)
        _atomic(vault / "HEAD", seal.encode(), fd)
        return seal


def recover(journal_dir, vault_dir, *, seal, expected, offline_parent=None):
    """Recover to a private, key-only directory. Never replace a live database."""
    with _exclusive(journal_dir, vault_dir) as (
        root,
        vault,
        _,
        directory,
        key,
        current,
    ):
        _need(_digest(seal) and current == seal, "superseded study receipt")
        data = _receipt(vault, key, seal)
        if offline_parent is not None:
            # Explicit immediate predecessor only, on a fresh isolated copy.
            _need(data["previous"] == offline_parent, "unrelated predecessor")
            child = data["journal"]
            data = _receipt(vault, key, offline_parent)
            _need(data["journal"]["entries"] < child["entries"])
        _matches(data["journal"], expected)
        target = root / store.DB
        _need(not os.path.lexists(target), "existing study")
        for suffix in ("-wal", "-journal", "-shm"):
            _need(not os.path.lexists(root / (store.DB + suffix)), "unsettled SQLite")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / store.DB
            with path.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                _stream(vault, data, f.write)
                f.flush()
                os.fsync(f.fileno())
            with store.database(path, store.sha(key), False) as db:
                _matches(store.check(db, store.sha(key)), data["journal"])
            # Keep the journal lock through publication. A hard-link staging
            # step could leave two names after a crash, blocking every reader.
            _need(not os.path.lexists(target), "existing study")
            os.replace(path, target)
            os.fsync(directory)
        return data["image"]
