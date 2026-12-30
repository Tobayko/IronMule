"""Restrict a trusted CUDA initialization before opening experiment inputs.

Linux x86_64 only. The parent's deadline is independent of the child. No
candidate code, compiler, user-controlled library search or Internet socket
is allowed in the vendor setup phase. The original process-wide filters are
mandatory before loading a treatment and before launching any kernels.
"""

from __future__ import annotations

import ctypes as c
import errno
import os
import resource
import signal
import socket
import stat
import sys

from . import dream_device285_isolate as jail
from . import dream_device286 as original

need = jail.need
LIMITS = {"CORE": 0, "CPU": 150, "NOFILE": 256, "NPROC": 64, "FSIZE": 0}
EARLY_FILE = 32 << 20
ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin",
    "LC_ALL": "C.UTF-8",
    "HOME": "/nonexistent",
    "TMPDIR": "/nonexistent",
    "CUDA_CACHE_DISABLE": "1",
    "CUDA_MODULE_LOADING": "EAGER",
    "CUDA_VISIBLE_DEVICES": "0",
    "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64",
}


def _status():
    with open("/proc/self/status", encoding="ascii") as stream:
        return {
            key: val.strip() for key, val in (line.split(":", 1) for line in stream)
        }


def _identity():
    need(
        os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 65534
        and not os.getgroups()
        and os.environ == ENV,
        "unexpected user or runtime",
    )
    status = _status()
    need(
        all(int(status[k], 16) == 0 for k in ("CapEff", "CapInh", "CapPrm", "CapAmb"))
        and int(status["TracerPid"]) == 0,
        "privileged or traced process",
    )


def _stdio():
    for field in os.listdir("/proc/self/fd"):
        fd = int(field)
        try:
            item = os.fstat(fd)
        except OSError as exc:
            if exc.errno == errno.EBADF:  # the closed listdir descriptor
                continue
            raise
        need(
            fd in (0, 1, 2)
            and (
                stat.S_ISFIFO(item.st_mode)
                if fd
                else stat.S_ISCHR(item.st_mode) and item.st_rdev == os.makedev(1, 3)
            ),
            "inherited file",
        )
    for fd in range(3):
        os.fstat(fd)


def _bounds(limits):
    for k, value in limits.items():
        key = getattr(resource, "RLIMIT_" + k)
        hard = resource.getrlimit(key)[1]
        need(
            hard == resource.RLIM_INFINITY or hard >= value,
            "missing resource allowance",
        )
        resource.setrlimit(key, (value, value))
        need(resource.getrlimit(key) == (value, value), "limit not applied")


def _filter():
    # Allow only local Unix and kernel routing sockets during vendor setup.
    # Check native ABI and both socket and socketpair. Low words are the
    # native int arguments. No AF_PACKET, AF_VSOCK or Internet sockets.
    ops = [
        (0x20, 0, 0, 4),
        (0x15, 1, 0, 0xC000003E),
        (6, 0, 0, jail.DENY),
        (0x20, 0, 0, 0),
        (0x35, 0, 1, 0x40000000),
        (6, 0, 0, jail.DENY),
    ]
    for nr in jail.FORBIDDEN:
        if nr not in range(41, 56) and nr not in (288, 299, 304):
            ops.extend([(0x15, 0, 1, nr), (6, 0, 0, jail.DENY)])
    ops.extend(
        [
            (0x15, 2, 0, 41),
            (0x15, 1, 0, 53),
            (6, 0, 0, jail.ALLOW),
            (0x20, 0, 0, 16),
            (0x15, 4, 0, socket.AF_UNIX),
            (0x15, 0, 2, socket.AF_NETLINK),
            (0x20, 0, 0, 32),
            (0x15, 1, 0, 0),
            (6, 0, 0, jail.DENY),
            (6, 0, 0, jail.ALLOW),
        ]
    )
    buf = (jail._Filter * len(ops))(*(jail._Filter(*v) for v in ops))
    prog = jail._Program(len(ops), buf)
    libc = c.CDLL(None, use_errno=True)
    need(libc.syscall(317, 1, 1, c.byref(prog)) == 0, "initial filter unavailable")
    return jail.d.digest(bytes(buf))


def begin(parent):
    """Call only from an already unprivileged, supervised child."""
    need(
        __debug__
        and sys.platform == "linux"
        and os.uname().machine == "x86_64"
        and sys.byteorder == "little"
        and c.sizeof(c.c_void_p) == 8
        and sys.flags.isolated
        and sys.flags.no_site
        and sys.flags.dont_write_bytecode
        and type(parent) is int
        and parent > 0,
        "invalid worker",
    )
    _identity()
    _stdio()
    libc = c.CDLL(None, use_errno=True)
    need(
        libc.prctl(1, signal.SIGKILL, 0, 0, 0) == 0
        and os.getppid() == parent
        and libc.prctl(38, 1, 0, 0, 0) == 0
        and libc.prctl(4, 0, 0, 0, 0) == 0
        and libc.prctl(39, 0, 0, 0, 0) == 1,
        "no parent or unexpected privilege",
    )
    _bounds({**LIMITS, "FSIZE": EARLY_FILE})
    first = _filter()
    for family in (socket.AF_INET, socket.AF_INET6, socket.AF_PACKET, 40):
        jail._prove(41, family, 1, 0)
    return first


def _unconnected():
    """Keep anonymous driver IPC, reject named peer connections."""
    for key in os.listdir("/proc/self/fd"):
        fd = int(key)
        try:
            descriptor = os.fstat(fd)
        except OSError as exc:
            if exc.errno == errno.EBADF:
                continue
            raise
        if not stat.S_ISSOCK(descriptor.st_mode):
            continue
        sock = socket.socket(fileno=fd)
        try:
            need(
                sock.family in (socket.AF_NETLINK, socket.AF_UNIX), "network descriptor"
            )
            try:
                peer = sock.getpeername()
            except OSError as exc:
                need(exc.errno == errno.ENOTCONN, "unknown socket peer")
            else:
                need(
                    peer in ("", b"")
                    if sock.family == socket.AF_UNIX
                    else peer == (0, 0),
                    "inherited named connection",
                )
        finally:
            sock.detach()


def before_load(parent):
    """Reinstate the original file limit and full V285 filter for all threads."""
    _identity()
    _unconnected()
    _bounds(LIMITS)
    start = jail._install(jail.FORBIDDEN, False)
    need(
        start == original.FIRST
        and os.getppid() == parent
        and _status()["NoNewPrivs"] == "1",
        "lost driver boundary",
    )
    for family in (socket.AF_UNIX, socket.AF_INET, socket.AF_NETLINK):
        jail._prove(41, family, 1, 0)
    return {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "limits": dict(LIMITS),
        "start": start,
    }


def before_launch():
    seal = jail.seal()
    need(seal == original.FINAL, "incorrect execution boundary")
    return seal
