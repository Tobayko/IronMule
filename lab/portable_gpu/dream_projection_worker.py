"""Run one projection tool as a supervised namespace init.

Keep historic replay sandboxes byte-for-byte unchanged. No project, model
directory, socket, credentials or GPUs are mounted into the new worker.
"""

import json
import os
import signal
import subprocess
from contextlib import ExitStack
from tempfile import TemporaryFile

from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from .dream_device284 import need

NS = ("cgroup", "ipc", "mnt", "net", "pid", "uts")


def validate(status, code, orphans, reject=False):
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
        and type(reject) is bool
        and code == (41 if reject else 0)
        and orphans == []
        and type(stop) is dict
        and set(stop) == {"exit-code"}
        and type(stop["exit-code"]) is int
        and stop["exit-code"] == code,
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


def invoke(args, mount, dest=None, *, reject=False):
    compile_step = args[0] == "/usr/bin/g++"
    if compile_step:
        need(
            not reject
            and (
                (
                    args == ["/usr/bin/g++", "-dumpfullversion"]
                    and not mount
                    and dest is None
                )
                or (set(mount) == {"/probe.cpp"} and dest is not None)
            ),
            "invalid build mount",
        )
    else:
        need(
            args == ["/cpu"]
            and set(mount) == {"/gate", "/up", "/cpu", "/input"}
            and dest is not None,
            "invalid worker mount",
        )
    if dest:
        dest.mkdir(mode=0o700)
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
            "--cpu=245",
            "--",
            "/usr/bin/bwrap",
            "--unshare-user",
            "--uid",
            "65534",
            "--gid",
            "65534",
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
        for key, value in box._environment({}).items():
            cmd.extend(["--setenv", key, value])
        fds = [monitor.fileno()]
        for target, path in mount.items():
            need(
                path.is_file()
                and not path.is_symlink()
                and (dest is None or dest not in path.parents),
                "invalid private file",
            )
            fds.append(box._mount(stack, path, False))
            cmd.extend(["--ro-bind-fd", str(fds[-1]), target])
        if dest:
            fds.append(box._mount(stack, dest, True))
            cmd.extend(["--bind-fd", str(fds[-1]), "/out"])
        with reap.collector() as children:
            task = subprocess.Popen(
                [*cmd, "--", *args],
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
                code = task.wait(240)
            except BaseException:
                try:
                    os.killpg(task.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                task.wait()
                raise

        def read(f, limit):
            need(f.seek(0, os.SEEK_END) <= limit, "excessive output")
            f.seek(0)
            return f.read()

        data, stderr, status = (
            read(out, box._CAPTURE),
            read(err, box._CAPTURE),
            read(monitor, 4096),
        )

        if code != (41 if reject else 0):
            raise subprocess.CalledProcessError(code, args, data, stderr)
        report = validate(status, code, children, reject)
        need(
            not stderr and all(report[k + "-namespace"] != v for k, v in root.items()),
            "unclean projection worker",
        )
        need(not reject or not data, "foreign rejection")
        return data
