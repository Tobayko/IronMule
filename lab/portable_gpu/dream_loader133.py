"""Offline-only loader audit for the pinned Linux x86-64 AM1 v2 diagnostic stack.

Checking dlsym on a separate backend handle is insufficient. Verify the
consumer's relocated jump slots as well, without starting the GGML registry.
"""

import ctypes
import inspect
import json
import os
from pathlib import Path

from ironmule import ggml_binary as registry
from ironmule._experience_store import encode, sha

from . import dream_backend129 as build
from .dream_match import need

LLAMA = "libllama.so.1"
REG = "libggml.so.1"
CPU = "libggml-cpu.so.1"
CUDA = "libggml-cuda.so.1"
BASE = "libggml-base.so.1"
PINS = {
    LLAMA: "071a4c361522eed2921e008765de52a5d77f336a59af51673d6a74daf4a28f10",
    REG: "70401466e0c9d5e075a0a2170bcc7bf72fb94adaa8ceca3eb2c192f9c11af95a",
    CPU: "89e15d78e9a85e9f7cd18e8758a73b8a5b2721969911edf44de78572959069a0",
    CUDA: "828ec7d95f0404140f51a115d3f2548af8a5c60d30068eb822277dd207a9401f",
    **build.LINK_INPUTS,
}
READER = "18283ad7a19e585b23c6a8c915a930904f1610b74bb5372f94804975c0d5b924"
EXPORTS = {
    LLAMA: [
        "llama_backend_init",
        "llama_decode",
        "ironmule_argmax_only_version",
        "ironmule_set_argmax_only",
        "ironmule_get_argmax_token",
    ],
    REG: ["ggml_backend_reg_count", "ggml_backend_reg_get"],
    BASE: ["ggml_init", "ggml_backend_reg_name"],
    CPU: ["ggml_backend_cpu_reg"],
    CUDA: build.EXPORTS,
}
# R_X86_64_JUMP_SLOT offsets in the exact consumers pinned above, not
# profiler-provided offsets. No untrusted address is ever dereferenced.
SLOTS = {
    LLAMA: {
        "ggml_backend_reg_count": 0x49C720,
        "ggml_backend_reg_get": 0x49D6F0,
        "ggml_init": 0x49DDD0,
        "ggml_backend_reg_name": 0x49E788,
        "ironmule_reduce_cuda": 0x49F000,
    },
    REG: {
        "ggml_backend_cpu_reg": 0xC048,
        "ggml_backend_cuda_reg": 0xC1F8,
    },
}


def _validate(targets, resolved):
    expected = {
        (lib, name): targets[name] for lib, group in SLOTS.items() for name in group
    }
    need(resolved == expected, "different call target")


def _worker():
    def inventory():
        ids = {}
        for soname, pin in PINS.items():
            path = Path("/deps") / soname
            meta = registry._stat_id(path.stat())
            need(registry._digest(str(path), meta) == pin, "unverified library")
            ids[soname] = meta[:2]
        return ids

    need(
        os.uname().machine == "x86_64" and ctypes.sizeof(ctypes.c_void_p) == 8,
        "wrong ABI",
    )
    need(
        not any(Path("/tmp").iterdir()) and os.getenv("LD_LIBRARY_PATH") == "/deps",
        "unexpected lookup path",
    )
    ids = inventory()
    lib = ctypes.CDLL("/deps/" + LLAMA, mode=os.RTLD_LOCAL | os.RTLD_NOW)
    maps = registry._mappings()
    need(
        maps and all(list(maps.values()).count(v) == 1 for v in ids.values()),
        "missing or duplicate mapping",
    )
    lookup = ctypes.CDLL(None).dladdr
    lookup.argtypes = [ctypes.c_void_p, ctypes.POINTER(registry._Object)]
    lookup.restype = ctypes.c_int
    bases, targets = {}, {}
    for soname, names in EXPORTS.items():
        for name in names:
            address = ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
            obj = registry._Object()
            need(
                address
                and lookup(address, ctypes.byref(obj))
                and obj.address == address
                and obj.symbol == name.encode()
                and obj.path == ("/deps/" + soname).encode()
                and maps.get(obj.base) == ids[soname]
                and bases.setdefault(soname, obj.base) == obj.base,
                "wrong export owner",
            )
            targets[name] = address

    regions = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        limits, flags, _, dev, ino, *_rest = line.split()
        lo, hi = (int(n, 16) for n in limits.split("-"))
        key = (os.makedev(*(int(v, 16) for v in dev.split(":"))), int(ino))
        if flags[0] == "r":
            regions.append((lo, hi, key))

    def check_range(soname, ptr, n):
        need(
            any(
                lo <= ptr and ptr + n <= hi and key == ids[soname]
                for lo, hi, key in regions
            ),
            "unmapped range",
        )

    # Read the x86-64 constant return value, do not call the function.
    version = targets["ironmule_argmax_only_version"]
    check_range(LLAMA, version, 6)
    need(
        ctypes.string_at(version, 6) == bytes.fromhex("b802000000c3"), "unexpected AM1"
    )
    resolved = {}
    for consumer, group in SLOTS.items():
        for name, offset in group.items():
            ptr = bases[consumer] + offset
            check_range(consumer, ptr, 8)
            resolved[consumer, name] = ctypes.c_void_p.from_address(ptr).value
    _validate(targets, resolved)
    # Negative controls change only copies of observations. Never write into a library.
    for key in resolved:
        foreign = dict(resolved)
        foreign[key] = targets["llama_decode"]
        try:
            _validate(targets, foreign)
        except ValueError:
            continue
        raise RuntimeError("foreign slot accepted")
    need(inventory() == ids, "image changed")
    return {
        "symbols": len(targets),
        "slots": len(resolved),
        "rejected": len(resolved),
        "version": 2,
        "subscription": hasattr(lib, "ironmule_set_argmax_callback"),
    }


def program():
    code = """import ctypes,json,os,runpy
from pathlib import Path
from types import SimpleNamespace
registry=SimpleNamespace(**runpy.run_path("/reader.py"))
def need(ok,why):
    if not ok: raise ValueError(why)
"""
    for key in ("PINS", "EXPORTS", "SLOTS", "LLAMA"):
        code += key + "=" + repr(globals()[key]) + "\n"
    return (
        code
        + inspect.getsource(_validate)
        + inspect.getsource(_worker)
        + "\nprint(json.dumps(_worker()))\n"
    ).encode()


def expected():
    return {
        "symbols": sum(map(len, EXPORTS.values())),
        "slots": 7,
        "rejected": 7,
        "version": 2,
        "subscription": False,
    }


def audit(inputs, work):
    """Use only the original signed input set, mounted privately by exact SONAME."""
    need(inputs.keys() == PINS.keys(), "incomplete stack")
    work.mkdir(mode=0o700)
    mounts = {}
    for name, pin in PINS.items():
        src = inputs[name]
        need(
            src.is_file()
            and src.resolve(strict=True) == src
            and registry._digest(str(src), registry._stat_id(src.stat())) == pin,
            "foreign image",
        )
        mounts["/deps/" + name] = src
    reader = Path(registry.__file__).read_bytes()
    need(sha(reader) == READER, "changed mapping reader")
    for filename, data in (("reader.py", reader), ("worker.py", program())):
        dest = work / filename
        dest.write_bytes(data)
        mounts["/" + filename] = dest
    with build.reap.collector() as children:
        result = build.box.run(
            ["/usr/bin/python3", "-I", "-B", "/worker.py"],
            mounts,
            env={"LD_LIBRARY_PATH": "/deps", "OMP_NUM_THREADS": "1"},
            timeout=60,
        )
    need(
        children == [0]
        and not result.stderr
        and encode(json.loads(result.stdout)) == encode(expected()),
        "unbound loader result",
    )
    return {
        "images": PINS,
        "reader": READER,
        "worker": sha(program()),
        "observed": expected(),
        "exports": EXPORTS,
        "jump_slots": SLOTS,
        "driver_stub": True,
        "device_execution": False,
        "registry_invoked": False,
        "model_started": False,
    }
