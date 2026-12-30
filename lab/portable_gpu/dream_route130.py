"""Strict Qwen3.5 diagnostic boundary for the graph-free, eight-of-256 route."""

import ctypes
import os
import struct
from pathlib import Path

import numpy as np

from ironmule import ggml_binary as registry
from ironmule._experience_store import encode, sha

from . import dream_backend129 as build
from . import dream_sim126 as fixtures
from .dream_match import need

wire = build.wire
REQUIRED = {
    "GGML_CUDA_DISABLE_GRAPHS": "1",
    "IRONMULE_GGML_REDUCTION_TRIAL": "1",
    "IRONMULE_GGML_PREFILL_BATCH": "1",
    "IRONMULE_ARGMAX": "1",
    "IRONMULE_GGML_PACK": "0",
    "IRONMULE_KG": "0",
    "IRONMULE_W4": "0",
    "IRONMULE_PILOT": "0",
}
PITCH = 256


def environment(env):
    need(all(env.get(k) == v for k, v in REQUIRED.items()), "changed setup")
    need(
        not any(
            k in env
            for k in ("GGML_BACKEND_PATH", "LD_PRELOAD", "LD_AUDIT", "RUNPOD_API_KEY")
        )
        and not any(
            k.startswith(("LLAMA_MOE_", "IRONMULE_MOE_", "GGML_CUDA_"))
            and k not in REQUIRED
            for k in env
        ),
        "routing or backend override",
    )


def abi(lib, path, pin):
    """Check all entry points against the actual loaded inode, including dlsym dependencies."""
    target = Path(path).resolve(strict=True)
    identity = registry._stat_id(target.stat())
    need(registry._digest(str(target), identity) == pin, "backend digest")
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(registry._Object)]
    dladdr.restype = ctypes.c_int
    maps = registry._mappings()
    need(bool(maps), "unverified loader mappings")
    bases = set()
    for name in build.EXPORTS:
        address = ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
        obj = registry._Object()
        need(
            address
            and dladdr(address, ctypes.byref(obj))
            and obj.address == address
            and obj.symbol == name.encode()
            and obj.path
            and Path(os.fsdecode(obj.path)).resolve(strict=True) == target
            and maps.get(obj.base) == identity[:2],
            "foreign function",
        )
        bases.add(obj.base)
    need(
        len(bases) == 1 and registry._stat_id(target.stat()) == identity,
        "multiple or changed images",
    )
    return {"backend": pin, "functions": build.EXPORTS, "same_mapping": True}


def registered(engine, lib, path, scope):
    environment(os.environ)
    from ironmule import ggml_engine as gg

    from . import cuda_dream

    need(
        cuda_dream._hardware() == scope["hardware"]
        and gg.cuda_kernel_device(engine.L)
        and engine.gpu_layers == 999
        and engine.recurrent
        and engine.prefill_batch
        and not engine.prefix_reuse
        and not engine.pack
        and not engine.speculate
        and not engine.settings.get("kv_unified")
        and engine.settings.get("flash_attn")
        and engine._argmax_only is not None
        and engine.threads == 6
        and engine.seqs == 16
        and engine.seq_ctx == 1024,
        "changed inference configuration",
    )
    handle = engine.L.llama_cpp._lib
    need(registry.loaded_objects(handle) == scope["binary"], "changed registry")
    images = list(registry._mapped_images(handle, only="backend/CUDA"))
    need(
        len(images) == 1 and images[0][1] == str(Path(path).resolve(strict=True)),
        "registry mismatch",
    )
    proof = abi(lib, path, scope["binary"]["backend/CUDA"])
    lib.ironmule125_begin.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.ironmule125_begin.restype = ctypes.c_int
    lib.ironmule125_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ironmule125_end.restype = ctypes.c_int
    return proof


def layout(raw, ref):
    """Reject compact or padded-for-testing top-k views even if the eight picks agree."""
    offset = 0
    count = 0
    for shape in ref["full_shapes"]:
        n = shape["prompt"]
        if not n:
            continue
        need(
            not shape["decode"] and 0 < shape["logits"] <= 8,
            "unexpected final-layer dispatch",
        )
        words = wire.words(n, ref["width"])
        extent = wire.LAYERS * words
        need(offset + extent * 4 <= len(raw), "short route data")
        rows = np.frombuffer(raw, "<i4", extent, offset).reshape(wire.LAYERS, words)
        need(np.all(rows[:, 4] == PITCH), "wrong top-k pitch")
        count += wire.LAYERS
        offset += extent * 4
    need(offset == len(raw) and count, "unbound route data")
    return count


def synthetic(n, width, key, offset=0, poison=-1):
    """Exercise all 248 unused columns with a distinct sentinel in each row."""
    host = bytearray()
    compact = bytearray(fixtures.packet(n, width, key, offset)[1])
    words = wire.words(n, width)
    for i, (_, maps, picks) in enumerate(fixtures.bodies(n, width, offset)):
        slots = np.arange(n * PITCH, dtype="<i4").reshape(n, PITCH)
        slots[:] = poison * (slots + 1)
        slots[:, :8] = picks[:, :8]
        host.extend(
            bytes.fromhex(key)
            + struct.pack("<3i", n, width, PITCH)
            + maps
            + slots.tobytes()
        )
        struct.pack_into("<i", compact, 4 * (i * words + 4), PITCH)
    return bytes(host), bytes(compact)


def padded_test():
    host = bytearray(struct.pack("<I", 4))
    output = bytearray()
    samples = []
    for n, width in ((110, 8), (298, 16)):
        key = sha(encode(["poison test", n, width]))
        ref = {"width": width, "full_shapes": [{"prompt": n, "logits": 2, "decode": 0}]}
        first, packed = synthetic(n, width, key, poison=1)
        second, other = synthetic(n, width, key, poison=-1)
        need(
            first != second and other == packed and layout(packed, ref) == 39,
            "bad padding fixture",
        )
        rows = wire.unpack(packed, n, width, key)
        host.extend(first + second)
        output.extend(packed + other)
        samples.append(
            {"rows": n, "width": width, "slots": len(rows) * 2, "packet": sha(packed)}
        )
    return bytes(host), bytes(output), samples


def offline_abi(image, pin, inputs, work):
    """Eagerly relocate a private image with a driver stub. No GGML or CUDA API calls."""
    import inspect
    import json

    need(
        image.resolve(strict=True) == image
        and registry._digest(str(image), registry._stat_id(image.stat())) == pin,
        "unexpected image",
    )
    worker = work / "check.py"
    work.mkdir(mode=0o700)
    # Stage only the exact validator and the standard-library-only mapping reader.
    program = (
        """import ctypes,json,os,runpy,sys
from pathlib import Path
from types import SimpleNamespace
registry=SimpleNamespace(**runpy.run_path("/reader.py"))
build=SimpleNamespace(EXPORTS=json.loads(sys.argv[2]))
def need(ok,why):
    if not ok: raise ValueError(why)
"""
        + inspect.getsource(abi)
        + """
library=ctypes.CDLL("/image",mode=os.RTLD_LOCAL|os.RTLD_NOW)
proof=abi(library,"/image",sys.argv[1])
# An unrelated address must be rejected even when the expected image is loaded.
foreign=SimpleNamespace(ironmule125_begin=ctypes.CDLL(None).getpid)
try:
    abi(foreign,"/image",sys.argv[1])
except ValueError as exc:
    if str(exc)!="foreign function": raise
else:
    raise RuntimeError("foreign ABI accepted")
print(json.dumps(proof))
"""
    )
    worker.write_text(program)
    reader = work / "reader.py"
    reader.write_bytes(Path(registry.__file__).read_bytes())
    mounts = {
        **build.libraries(inputs),
        "/check.py": worker,
        "/reader.py": reader,
        "/image": image,
    }
    with build.reap.collector() as children:
        p = build.box.run(
            [
                "/usr/bin/python3",
                "-I",
                "-B",
                "/check.py",
                pin,
                encode(build.EXPORTS).decode(),
            ],
            mounts,
            env={"LD_LIBRARY_PATH": "/deps"},
            timeout=60,
        )
    need(children == [0] and not p.stderr, "unexpected loader activity")
    proof = json.loads(p.stdout)
    need(
        proof == {"backend": pin, "functions": build.EXPORTS, "same_mapping": True},
        "unbound ABI report",
    )
    return {
        **proof,
        "foreign_rejected": True,
        "driver_stub": True,
        "device_execution": False,
        "ggml_registration_called": False,
        "worker": sha(worker.read_bytes()),
        "reader": sha(reader.read_bytes()),
    }
