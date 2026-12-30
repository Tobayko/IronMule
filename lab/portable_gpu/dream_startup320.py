"""Isolated CUDA readiness probe. A startup fault is never a kernel label.

The trusted launcher must drop privileges, bind the child to its parent, strip
its environment, bound both pipes and kill the group on deadline. Only the
original read-only inputs are needed. Do not fetch matrices or run study code
in this process. No free text, UID, machine path, or traceback leaves it.
"""

import json
import os

from . import dream_device285_work as w

d = w.d
need = d.need
SCHEMA = "ironmule.cuda-start-fault/1"
LIMIT = 640
CLOSE = (
    "cuCtxSynchronize",
    "cuMemFree_v2",
    "cuEventDestroy_v2",
    "cuModuleUnload",
    "cuCtxDestroy_v2",
)
PHASES = {
    "isolate": (),
    "inputs": (),
    "images": (),
    "init": (
        "cuInit",
        "cuDriverGetVersion",
        "cuDeviceGetCount",
        "cuDeviceGet",
        "cuDeviceGetName",
        "cuDeviceGetAttribute",
        "cuDeviceTotalMem_v2",
        "cuCtxCreate_v2",
        "cuMemGetInfo_v2",
        "cuEventCreate",
    ),
    "load": (
        "cuModuleLoadData",
        "cuModuleGetFunction",
        "cuFuncGetAttribute",
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
    ),
    "allocate": ("cuMemAlloc_v2", "cuMemcpyHtoD_v2"),
    "seal": (),
    "sentinel": ("cuMemcpyDtoH_v2",),
    "close": CLOSE,
}
KINDS = ("driver", "os", "check", "other")


def error(exc, phase):
    """Retain only a driver call and numeric result from Driver.check."""
    if type(exc) is RuntimeError and exc.args and type(exc.args[0]) is str:
        value = exc.args[0]
        if len(value) <= 96:
            fn, sep, code = value.partition(" failed with ")
            if (
                sep
                and fn in PHASES[phase]
                and fn in w.driver.FUNCTIONS
                and 1 <= len(code) <= 4
                and code.isascii()
                and code.isdecimal()
                and code[0] != "0"
            ):
                return ["driver", fn, int(code)]
    return [
        "os"
        if isinstance(exc, OSError)
        else "check"
        if type(exc) is ValueError
        else "other",
        None,
        None,
    ]


def _bound(challenge, archive):
    need(
        type(archive) is str
        and len(archive) == 64
        and bytes.fromhex(archive).hex() == archive
        and archive != "0" * 64
        and type(challenge) is str
        and len(challenge) == 64
        and challenge != "0" * 64
        and bytes.fromhex(challenge).hex() == challenge,
        "bad probe binding",
    )
    return d.digest(d.encode([SCHEMA, challenge, w.SPEC, archive]))


def _encode(binding, phase, issue, cleanup):
    result = d.encode(
        {
            "schema": SCHEMA,
            "binding": binding,
            "phase": phase,
            "issue": issue,
            "cleanup": cleanup,
            "launches": 0,
            "success": False,
            "measured": False,
        }
    )
    need(len(result) < LIMIT, "unbounded startup diagnostic")
    return result + b"\n"


def probe(challenge):
    """Dedicated, unprivileged process only. Exactly the original readiness checks."""
    binding = _bound(challenge, w.XZ)
    need(os.getuid() == os.getgid() == 65534 and not os.getgroups(), "probe isolation")
    gpu = problem = cleanup = None
    phase = "isolate"
    try:
        w.jail.start()
        phase = "inputs"
        w.inputs()
        phase = "images"
        info, cubes = w.images()
        phase = "init"
        gpu = w.driver.Driver()
        phase = "load"
        for name in cubes:
            gpu.load(name, cubes[name], info[name])
        phase = "allocate"
        gpu.allocation("sentinel", bytes(4096))
        phase = "seal"
        w.jail.seal()
        phase = "sentinel"
        gpu.validate(True)
    except Exception as exc:  # noqa: BLE001 - never emit private tracebacks
        problem = error(exc, phase)
    finally:
        if gpu is not None:
            try:
                gpu.close()
            except Exception as exc:  # noqa: BLE001 - never emit private tracebacks
                if problem is None:
                    phase = "close"
                    problem = error(exc, phase)
                else:
                    cleanup = error(exc, "close")
    if problem is None:
        return 0, b"ready\n"
    return 1, _encode(binding, phase, problem, cleanup)


def _check(info, phase):
    need(
        type(info) is list and len(info) == 3 and info[0] in KINDS,
        "unexpected diagnostic",
    )
    kind, call, code = info
    if kind == "driver":
        need(
            call in PHASES[phase]
            and call in w.driver.FUNCTIONS
            and type(code) is int
            and 0 < code <= 9999,
            "wrong driver error",
        )
    else:
        need(call is None and code is None, "extra diagnostic")
    return info


def failure(challenge, code, out, err, *, archive=w.XZ):
    """Read only clean, nonzero exits. Never interpret malformed input as a result."""
    need(
        type(code) is int
        and code == 1
        and type(out) is bytes
        and 0 < len(out) <= LIMIT
        and type(err) is bytes
        and not err,
        "ambiguous startup failure",
    )
    data = json.loads(out)
    need(
        type(data) is dict
        and type(data.get("phase")) is str
        and data["phase"] in PHASES
        and {"cleanup", "issue"} <= data.keys(),
        "missing startup failure",
    )
    phase = data["phase"]
    issue = _check(data["issue"], phase)
    cleanup = data["cleanup"]
    if cleanup is not None:
        need(phase in ("load", "allocate", "seal", "sentinel"), "impossible cleanup")
        _check(cleanup, "close")
    need(
        out == _encode(_bound(challenge, archive), phase, issue, cleanup),
        "unbound or altered diagnostics",
    )
    return {
        "phase": phase,
        "issue": issue,
        "cleanup": cleanup,
        "root_cause_confirmed": False,
        "class_name": "technical",
        "timings": None,
        "training_labels": 0,
        "max_retries": 0,
        "qualified": False,
        "adopt": False,
    }
