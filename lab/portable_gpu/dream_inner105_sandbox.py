"""One private CPU process tree per lab operation, with no fallback.

Only the trusted controller selects the staged, credential-free input trees,
environment and argv. Never mount a live project, journal or home directory.
Use a fresh output directory for each step and verify its contents separately.
"""

import math
import os
import re
import signal
import stat
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

_ENV = {
    "PATH",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONNOUSERSITE",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES",
    "LLAMA_CPP_LIB_PATH",
    "LD_LIBRARY_PATH",
}
_RESERVED = {
    "bin",
    "usr",
    "proc",
    "sys",
    "dev",
    "lib",
    "lib64",
    "tmp",
    "etc",
    "out",
    "root",
    "home",
    "run",
    "var",
    "workspace",
}
_CAPTURE = 8 << 20


def _environment(overrides):
    values = {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "LANG": "C",
        "PATH": "/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    for key, value in overrides.items():
        if (
            (key not in _ENV and not re.fullmatch(r"IRONMULE_[A-Z0-9_]+", key))
            or any(
                t in key
                for t in ("SECRET", "KEY", "TOKEN", "CREDENTIAL", "PASSWORD", "AUTH")
            )
            or type(value) is not str
            or "\0" in value
            or (key == "CUDA_VISIBLE_DEVICES" and value not in ("-1", ""))
        ):
            raise ValueError("unapproved sandbox environment")
        values[key] = value
    return values


def _mount(stack, host, writable):
    if (
        not host.is_absolute()
        or len(host.parts) < 3
        or host.parts[1] in {"etc", "proc", "sys", "root", "home"}
        or (host.parts[1] == "dev" and (host.parts[2] != "shm" or len(host.parts) < 4))
        or host.resolve(strict=True) != host
    ):
        raise ValueError("unsafe sandbox path")
    fd = os.open(host, os.O_PATH | os.O_NOFOLLOW)
    stack.callback(os.close, fd)
    info = os.fstat(fd)
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise ValueError("unsupported mount type")
    if writable and (
        not stat.S_ISDIR(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o700
        or info.st_uid != os.getuid()
        or any(host.iterdir())
    ):
        raise ValueError("expected an empty private output directory")
    return fd


def run(
    argv: list[str],
    mounts: dict[str, Path],
    writable: Path | None = None,
    *,
    env=None,
    timeout=120,
) -> subprocess.CompletedProcess[bytes]:
    """Run a bounded worker under Linux bubblewrap. Raise on any setup failure."""
    if (
        type(argv) is not list
        or not argv
        or not all(type(a) is str and "\0" not in a for a in argv)
        or not argv[0]
    ):
        raise ValueError("invalid command")
    if type(timeout) not in (int, float) or not 0 < timeout <= 1800:
        raise ValueError("invalid time limit")
    cmd = [
        "/usr/bin/prlimit",
        "--core=0",
        "--fsize=134217728",
        "--as=12884901888",
        "--nofile=256",
        "--nproc=128",
        f"--cpu={math.ceil(3 * timeout)}",
        "--",
        "/usr/bin/bwrap",
        "--unshare-user",
        "--disable-userns",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        str(256 << 20),
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
    ]
    for key, value in _environment(env if env is not None else {}).items():
        cmd.extend(["--setenv", key, value])
    with ExitStack() as stack:
        fds = []
        targets = []
        for target, host in mounts.items():
            dest = Path(target)
            if (
                not re.fullmatch(r"/[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*", target)
                or ".." in dest.parts
                or str(dest) != target
                or dest.parts[1] in _RESERVED
                or any(d in dest.parents or dest in d.parents for d in targets)
                or (
                    writable is not None
                    and (
                        host == writable
                        or host in writable.parents
                        or writable in host.parents
                    )
                )
            ):
                raise ValueError("invalid or overlapping mount")
            targets.append(dest)
            fds.append(_mount(stack, host, False))
            cmd.extend(["--ro-bind-fd", str(fds[-1]), target])
        if writable is not None:
            fds.append(_mount(stack, writable, True))
            cmd.extend(["--bind-fd", str(fds[-1]), "/out"])
        # Anonymous files keep pipe floods out of the supervising process.
        out, err = (
            stack.enter_context(TemporaryFile(dir="/dev/shm")) for _ in range(2)
        )
        proc = subprocess.Popen(
            [*cmd, "--", *argv],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            pass_fds=fds,
            start_new_session=True,
            env={},
            cwd="/",
            umask=0o077,
        )
        try:
            proc.wait(timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        for f in (out, err):
            if f.seek(0, os.SEEK_END) > _CAPTURE:
                raise ValueError("sandbox output limit exceeded")
            f.seek(0)
        result = subprocess.CompletedProcess(
            argv, proc.returncode, out.read(), err.read()
        )
        result.check_returncode()
        return result
