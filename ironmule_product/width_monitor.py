"""One private snapshot for an idle GGML worker.

Requests still use the existing bounded protocol. There is no reader thread,
shared lock, persistent filename, or path back into the scheduler. A damaged
or incomplete frame falls back to the last finished request's report.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import mmap
import os
import stat
import tempfile

ENV = "_IRONMULE_WIDTH_VIEW_FD"
LIMIT = 128 * 1024
_MAGIC = b"IronMule width 1\n"
_HEADER = len(_MAGIC) + 4 + 32


@contextmanager
def channel(environment, *, enabled: bool):
    """Expose exactly one unlinked temporary descriptor to this spawn."""
    environment.pop(ENV, None)
    if not enabled:
        yield None, ()
        return
    try:
        temporary = tempfile.TemporaryFile()
    except OSError:
        yield None, ()
        return
    with temporary:
        try:
            fd = temporary.fileno()
            # Reserve the whole region up front. A sparse mapping could fault later on a full disk.
            if os.pwrite(fd, _MAGIC.ljust(LIMIT, b"\0"), 0) != LIMIT:
                raise OSError("incomplete monitor allocation")
            reader = mmap.mmap(fd, LIMIT, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            yield None, ()
            return
        environment[ENV] = str(fd)
        try:
            yield reader, (fd,)
        finally:
            environment.pop(ENV, None)


def attach():
    """Consume the parent's fresh descriptor once. Never modify a named file."""
    try:
        fd = int(os.environ.pop(ENV, "-1"))
        if fd < 3:
            return None
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_size != LIMIT
                or os.pread(fd, len(_MAGIC), 0) != _MAGIC):
            return None
        try:
            return mmap.mmap(fd, LIMIT, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)
    except (OSError, ValueError, OverflowError):
        return None


def publish(view, report: dict) -> None:
    if view is None:
        return
    try:
        data = json.dumps(report, separators=(",", ":"), allow_nan=False).encode()
        if len(data) + _HEADER <= LIMIT:
            frame = len(data).to_bytes(4, "little") + hashlib.sha256(data).digest() + data
            view[len(_MAGIC):len(_MAGIC) + len(frame)] = frame
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        pass  # status failures must not affect a worker


def latest(view, last: dict | None) -> dict | None:
    if view is None:
        return last
    try:
        head = view[:_HEADER]
        length = int.from_bytes(head[len(_MAGIC):-32], "little")
        if not 0 < length <= LIMIT - _HEADER:
            return last
        data = view[_HEADER:_HEADER + length]
        if hashlib.sha256(data).digest() != head[-32:]:
            return last
        record = json.loads(data)
        if (isinstance(record, dict) and type(record.get("requests")) is int
                and record["requests"] >= (last or {}).get("requests", 0)):
            return record
    except (OSError, TypeError, ValueError, RecursionError):
        pass
    return last
