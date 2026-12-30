"""Observe a failing CPU worker without treating a crash as a valid result.

Bubblewrap still provides the PID namespace and all other limits.
The isolated observer runs as PID 1. Its exit is evidence of successful
observation only. The child signal is a separate, mandatory check.
"""

import base64
import signal

from ironmule._experience_store import encode

from . import dream_pairs488_check as faults
from .dream_match import need

PLAN = "f9a4c8ead09487c0c424f222120ef4aa2a240cc4f391cc923eb4c229b7e1c2f4"
PREFIX = ["/usr/bin/python3", "-I", "-B", "-S", "-c"]
ABORT = "import os; os.abort()"
REGULAR = "import os; os._exit(1)"
# The given argument is always one of three hard-coded commands. There is
# no interpretation of the model input or the child's stderr as source.
OBSERVER = r"""
import base64, json, os, subprocess, sys, tempfile
if os.getpid()!=1 or len(sys.argv)!=2:
    raise SystemExit(90)
args=json.loads(sys.argv[1])
with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
    cmd=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                         close_fds=True,env={})
    status=cmd.wait(60)
    if cmd.pid<=1 or out.seek(0,2)>512 or err.seek(0,2)>512:
        raise SystemExit(91)
    def read(f):
        f.seek(0)
        return base64.b64encode(f.read()).decode("ascii")
    try:
        os.waitpid(-1,os.WNOHANG)
    except ChildProcessError:
        pass
    else:
        raise SystemExit(92)
    print(json.dumps(dict(parent=1, child=cmd.pid, returncode=status, out=read(out), err=read(err))))
"""


def command(case):
    need(
        type(case) is str and case in ("abort", "regular", *faults.COVERAGE),
        "unexpected observer",
    )
    args = (
        ["/bin198/host"]
        if case in faults.COVERAGE
        else PREFIX + [ABORT if case == "abort" else REGULAR]
    )
    return PREFIX + [OBSERVER, encode(args).decode("utf8")]


def require_abort(case, report):
    need(
        type(case) is str
        and case in ("abort", *faults.COVERAGE)
        and type(report) is dict,
        "unknown injection",
    )
    raw = b"" if case == "abort" else ("fault-" + case + "\n").encode("ascii")
    child = report.get("child")
    need(
        type(child) is int
        and child > 1
        and encode(report)
        == encode(
            {
                "child": child,
                "parent": 1,
                "returncode": -int(signal.SIGABRT),
                "out": "",
                "err": base64.b64encode(raw).decode("ascii"),
            }
        ),
        "wrong rejection",
    )
