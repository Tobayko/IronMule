"""Reap detached bubblewrap children in a dedicated, single-task lab coordinator."""

import ctypes
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def _single_owner():
    root = Path("/proc/self/task")
    tasks = list(root.iterdir())
    if len(tasks) == 1:
        try:
            os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return
    raise RuntimeError("requires a dedicated coordinator with no children")


@contextmanager
def collector():
    """Use only in a dedicated CLI, around one synchronous sandbox invocation."""
    if sys.platform != "linux":
        raise RuntimeError("Linux required")
    _single_owner()
    libc = ctypes.CDLL(None, use_errno=True)
    get, set_flag = 37, 36  # PR_GET_CHILD_SUBREAPER, PR_SET_CHILD_SUBREAPER
    prior = ctypes.c_int()

    def control(key, arg):
        if libc.prctl(key, arg, 0, 0, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))

    control(get, ctypes.byref(prior))
    control(set_flag, 1)
    result = []
    try:
        yield result
    finally:
        try:
            deadline = time.monotonic() + 2.0
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    break
                if pid:
                    result.append(os.waitstatus_to_exitcode(status))
                elif time.monotonic() >= deadline:
                    raise RuntimeError("lingering sandbox child")
                else:
                    time.sleep(0.01)
        finally:
            control(set_flag, prior.value)
