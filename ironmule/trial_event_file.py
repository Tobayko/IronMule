"""Crash-visible local trial events on a private POSIX filesystem.

There is intentionally no reopen-for-append API. A lost invocation remains
visible. Only a separate consumer may accept a complete transcript, after
checking its semantics, chain, worker identities and independent monitor.
"""

import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from ._experience_store import encode, sha

MAX_BYTES = 1 << 20
MAX_RECORD = 16384
LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,87}")


def _require(rule):
    if not rule:
        raise ValueError("unverified local trial file")


def _line(item):
    _require(type(item) is dict)
    raw = encode(item)
    _require(0 < len(raw) <= MAX_RECORD and b"\n" not in raw)
    return raw + b"\n"


def _identity(fd, root, name, path, expected):
    a = os.fstat(fd)
    b = os.stat(name, dir_fd=root, follow_symlinks=False)
    m = os.fstat(root)
    _require(
        stat.S_ISREG(a.st_mode)
        and a.st_uid == m.st_uid == os.geteuid()
        and not ((a.st_mode | m.st_mode) & 0o077)
        and a.st_nlink == 1
        and os.path.samestat(a, b)
        and a.st_size == expected
        and path.resolve(strict=True) == path
        and os.path.samestat(m, path.lstat())
    )
    return a.st_ctime_ns, a.st_mtime_ns


def _write(fd, data):
    remaining = memoryview(data)
    while remaining:
        n = os.write(fd, remaining)
        _require(n > 0)
        remaining = remaining[n:]
    os.fsync(fd)


def _check_data(fd, root, name, path, expected):
    args = (fd, root, name, path, len(expected))
    before = _identity(*args)
    _require(
        os.pread(fd, len(expected) + 1, 0) == expected and _identity(*args) == before
    )


@contextmanager
def _new(root, path, name):
    _require(type(name) is str and LABEL.fullmatch(name))
    fd = os.open(
        name,
        os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=root,
    )
    try:
        _identity(fd, root, name, path, 0)
        os.fsync(root)
        yield fd
    finally:
        os.close(fd)


class EventFile:
    """One exclusive transcript with durable, ordered boundaries."""

    def __init__(self, path, root, name, fd):
        self._file = fd, root, name, path
        self._data = bytearray()
        self._sealed = False

    def append(self, item):
        _require(not self._sealed)
        raw = _line(item)
        _require(len(self._data) + len(raw) <= MAX_BYTES)
        _check_data(*self._file, self._data)
        _write(self._file[0], raw)
        self._data.extend(raw)
        _check_data(*self._file, self._data)

    def transcript(self):
        _require(self._data)
        _check_data(*self._file, self._data)
        return bytes(self._data)

    def seal(self, name, receipt):
        _require(
            not self._sealed
            and type(receipt) is dict
            and receipt.get("trace") == sha(self.transcript())
        )
        data = _line(receipt)
        _, root, _, path = self._file
        with _new(root, path, name) as fd:
            _write(fd, data)
            self._sealed = True
            os.fsync(root)
            _check_data(fd, root, name, path, data)
            self.transcript()


@contextmanager
def create(directory, name):
    """Create once, preserving partial records on failures and crashes."""
    path = Path(directory)
    _require(path.is_absolute() and path.resolve(strict=True) == path)
    root = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        state = os.fstat(root)
        _require(
            state.st_uid == os.geteuid()
            and not state.st_mode & 0o077
            and os.path.samestat(state, path.lstat())
        )
        with _new(root, path, name) as fd:
            log = EventFile(path, root, name, fd)
            try:
                yield log
            finally:
                log._sealed = True
                log._file = None
    finally:
        os.close(root)
