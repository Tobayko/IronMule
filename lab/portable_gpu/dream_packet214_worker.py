"""One fixed two-thread GGML worker, directly supervised as namespace PID 1.

Only the two pinned images and schedules from V213 are allowed. No subprocess
tree, shell, host working directory, writable host bind or GPU access.
"""

import json
import os
import signal
import subprocess
from contextlib import ExitStack
from tempfile import TemporaryFile
from time import monotonic_ns

from ironmule._experience_store import sha

from . import dream_packet213_build as build
from .dream_match import need

box = build.old.box
PHASES = ("check", "left", "right", "blind")
NS = ("cgroup", "ipc", "mnt", "net", "pid", "uts")


def validate(status, code, orphans):
    need(
        type(status) is bytes
        and 0 < len(status) <= 4096
        and status.count(b"\n") == 2
        and status.endswith(b"\n"),
        "incomplete monitor",
    )

    def fields(pairs):
        need(len(dict(pairs)) == len(pairs), "repeated status field")
        return dict(pairs)

    start, stop = (
        json.loads(line, object_pairs_hook=fields) for line in status.splitlines()
    )
    need(
        type(code) is int
        and code == 0
        and orphans == []
        and type(stop) is dict
        and set(stop) == {"exit-code"}
        and type(stop["exit-code"]) is int
        and stop["exit-code"] == 0,
        "unclean exit",
    )
    need(
        type(start) is dict
        and set(start) == {"child-pid", *(k + "-namespace" for k in NS)}
        and all(type(v) is int and v > 0 for v in start.values())
        and len(set(start.values())) == len(start),
        "namespace report",
    )
    return start


def run(stock, exe, menu, stage, ranks, proof, retain):
    mode = "checked" if stage == "check" else "native"
    need(
        __debug__
        and stage in PHASES
        and sha(exe.read_bytes()) == build.IMAGES[mode]
        and menu.read_bytes() == build.plan.schedule(ranks, proof, stage),
        "unregistered worker",
    )
    libs = build.libraries(stock)
    bindings = {"/bench": exe, "/schedule": menu, **libs}
    root = {k: os.stat("/proc/self/ns/" + k).st_ino for k in NS}
    with ExitStack() as stack:
        out, err, monitor = (
            stack.enter_context(TemporaryFile(dir="/dev/shm")) for _ in range(3)
        )
        cmd = [
            "/usr/bin/prlimit",
            "--core=0",
            "--fsize=134217728",
            "--as=12884901888",
            "--nofile=256",
            "--nproc=128",
            "--cpu=360",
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
            "--as-pid-1",
            "--json-status-fd",
            str(monitor.fileno()),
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
        for key, value in box._environment({"LD_LIBRARY_PATH": "/libs"}).items():
            cmd.extend(["--setenv", key, value])
        fds = [monitor.fileno()]
        for target, path in bindings.items():
            need(path.is_file() and not path.is_symlink(), "file mount required")
            fds.append(box._mount(stack, path, False))
            cmd.extend(["--ro-bind-fd", str(fds[-1]), target])
        start = monotonic_ns()
        with build.old.reap.collector() as children:
            task = subprocess.Popen(
                [*cmd, "--", "/bench"],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                pass_fds=tuple(fds),
                start_new_session=True,
                env={},
                cwd="/",
                umask=0o077,
            )
            try:
                code = task.wait(120)
            except BaseException:
                try:
                    os.killpg(task.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                task.wait()
                raise
        elapsed = monotonic_ns() - start

        def read(f, limit):
            need(f.seek(0, os.SEEK_END) <= limit, "excessive output")
            f.seek(0)
            return f.read()

        data, stderr, status = (
            read(out, 300000),
            read(err, box._CAPTURE),
            read(monitor, 4096),
        )
        retain(data, stderr, status, children, code)
        report = validate(status, code, children)
        need(
            not stderr
            and all(report[k + "-namespace"] != v for k, v in root.items())
            and sha(exe.read_bytes()) == build.IMAGES[mode]
            and menu.read_bytes() == build.plan.schedule(ranks, proof, stage)
            and build.libraries(stock) == libs,
            "isolation or image changed",
        )
        return data, elapsed
