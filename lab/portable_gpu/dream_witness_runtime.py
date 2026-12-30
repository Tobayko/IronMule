"""ABI and file binding of the diagnostic-only 78-slot observer.

The generated checker is for an offline disposable namespace with a stub only.
It cannot bless a driver, device, timing, performance result or serving change.
"""

import ctypes
import inspect
import os
from pathlib import Path

from ironmule import ggml_binary as registry
from ironmule._experience_store import DIGEST, encode, sha

from . import dream_route130 as route
from . import dream_witness_backend as build
from .dream_match import need

IMAGE = "ac2f3a0caed70bfae2105620955ba830438b06b7c73fc8de804ec03dece6a14a"
STUB = build.base.LINK_INPUTS["libcuda.so.1"]
PREVIOUS = tuple(
    f"ironmule{i}_{role}" for i in (125, 181, 206) for role in ("begin", "end")
)


def dependencies(pins, paths):
    """Match one backing inode per dependency and reject duplicate mapped libraries."""
    need(set(paths) == set(pins), "missing dependency")
    maps = registry._mappings()
    need(bool(maps), "unverified loader mappings")
    rows = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and int(fields[2], 16) == 0 and int(fields[4]):
            rows.append((int(fields[0].split("-")[0], 16), fields[-1]))
    checked = {}
    for name, pin in pins.items():
        path = paths[name]
        need(
            path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
            "indirect dependency",
        )
        identity = registry._stat_id(path.stat())
        group = name.split(".so")[0] + ".so"
        related = [
            (start, value)
            for start, value in rows
            if Path(value).name == group
            or Path(value).name.startswith(group + ".")
            or maps.get(start) == identity[:2]
        ]
        need(
            len(related) == 1
            and related[0][1] == str(path)
            and maps.get(related[0][0]) == identity[:2]
            and registry._digest(str(path), identity) == pin
            and registry._stat_id(path.stat()) == identity,
            "dependency mapping",
        )
        checked[name] = pin
    return checked


def require_driver(pins):
    """Necessary condition only. Never infer GPU access from a DSO or user-supplied flag."""
    driver = pins.get("libcuda.so.1")
    need(
        type(driver) is str and DIGEST.fullmatch(driver) and driver != STUB,
        "stub or unknown driver",
    )
    need(
        pins == {**build.base.LINK_INPUTS, "libcuda.so.1": driver},
        "changed runtime dependencies",
    )


def bind_live(engine, lib, path, scope, paths, pins):
    """Collect supplementary binding evidence in a separately authorized private worker.

    The caller must attest the hardware, pinned driver and session externally.
    No callable service path is registered, activated or authorized by this helper.
    """
    require_driver(pins)
    route.environment(os.environ)
    target = Path(path)
    need(
        target.is_absolute()
        and target.resolve(strict=True) == target
        and scope["binary"]["backend/CUDA"] == IMAGE,
        "wrong diagnostic backend",
    )
    evidence = dependencies(pins, paths)
    need(not any(hasattr(lib, n) for n in PREVIOUS), "stale observer")
    proof = abi(lib, target, IMAGE)
    from ironmule import ggml_engine as gg

    from . import cuda_dream

    handle = engine.L.llama_cpp._lib
    need(
        registry.loaded_objects(handle) == scope["binary"]
        and [
            name for _, name, _ in registry._mapped_images(handle, only="backend/CUDA")
        ]
        == [str(target)],
        "unbound registry",
    )
    device = cuda_dream._hardware()
    need(
        device == scope["hardware"]
        and device["gpu"] == "NVIDIA RTX A6000"
        and device["cc"] == "8.6"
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
    need(
        dependencies(pins, paths) == evidence and abi(lib, target, IMAGE) == proof,
        "image changed",
    )
    return {
        **proof,
        "dependencies": evidence,
        "execution_attested": False,
        "service_qualified": False,
    }


def check_inactive(lib):
    """Malformed inputs branch out before any device call in the pinned source."""
    begin, end = lib.ironmule250_begin, lib.ironmule250_end
    begin.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p]
    begin.restype = ctypes.c_int
    end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    end.restype = ctypes.c_int
    key = ctypes.create_string_buffer(bytes(range(32)), 32)
    count = 0
    for where, incorrect in enumerate(
        ((1, 257), (0, 16), (0, 3), (-1, 4), (-1, 55), (-1, 8), (None,))
    ):
        for value in incorrect:
            args = [55, 8, 2, 1, 13, 2, key]
            args[where] = value
            need(begin(*args) == 0 and end(None, 0) == 0, "accepted invalid geometry")
            count += 1
    need(
        begin(2, 8, 2, 0, 0, 0, key) == 0 and end(None, 0) == 0,
        "accepted invalid output count",
    )
    return count + 1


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


def loader_source():
    """Only bodies from this verifier, not from a candidate."""
    program = """import ctypes,json,os,re,runpy,sys
from pathlib import Path
from types import SimpleNamespace
registry=SimpleNamespace(**runpy.run_path("/reader.py"))
build=SimpleNamespace(EXPORTS=json.loads(sys.argv[2]))
pins=json.loads(sys.argv[3])
STUB=pins["libcuda.so.1"]
DIGEST=re.compile("[a-f0-9]{64}")
def need(ok,why):
    if not ok: raise ValueError(why)
"""
    for fn in (abi, dependencies, require_driver, check_inactive):
        program += "\n" + inspect.getsource(fn)
    program += """
need(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("LD_LIBRARY_PATH")=="/deps"
     and not list(Path("/dev").glob("nvidia*")) and os.getpid()==1,"unexpected device or loader")
library=ctypes.CDLL("/image",mode=os.RTLD_LOCAL|os.RTLD_NOW)
proof=abi(library,"/image",sys.argv[1])
paths={name:Path("/deps")/name for name in pins}
proof["dependencies"]=dependencies(pins,paths)
need(not any(hasattr(library,n) for n in json.loads(sys.argv[4])),"old observer")
try:
    require_driver(pins)
except ValueError as exc:
    if str(exc)!="stub or unknown driver": raise
else:
    raise RuntimeError("live driver accepted")
test={name:getattr(library,name) for name in build.EXPORTS}
bad=[]
for name in build.EXPORTS:
    wrong=SimpleNamespace(**{**test,name:ctypes.CDLL(None).getpid})
    try:
        abi(wrong,"/image",sys.argv[1])
    except ValueError as exc:
        if str(exc)!="foreign function": raise
        bad.append(name)
    else:
        raise RuntimeError("foreign ABI accepted")
proof["rejected"]=bad
proof["inactive_rejections"]=check_inactive(library)
need(abi(library,"/image",sys.argv[1])["same_mapping"] and dependencies(pins,paths)==pins,"remapped")
print(json.dumps(proof,sort_keys=True,separators=(",",":")))
"""
    return program.encode()


def loader_command():
    return [
        "/usr/bin/python3",
        "-I",
        "-B",
        "/check.py",
        IMAGE,
        encode(build.EXPORTS).decode(),
        encode(build.base.LINK_INPUTS).decode(),
        encode(PREVIOUS).decode(),
    ]


def expected():
    return {
        "backend": IMAGE,
        "functions": list(build.EXPORTS),
        "same_mapping": True,
        "dependencies": build.base.LINK_INPUTS.copy(),
        "rejected": list(build.EXPORTS),
        "inactive_rejections": 14,
    }


def offline(data):
    need(
        type(data) is bytes and data == encode(expected()) + b"\n", "unverified mapping"
    )
    return {
        "verification": expected(),
        "reader": sha(Path(registry.__file__).read_bytes()),
        "checker": sha(loader_source()),
        "command": sha(encode(loader_command())),
        "driver_stub": True,
        "device_execution": False,
        "performance_evidence": False,
        "launch_authorized": False,
        "serving_authorized": False,
    }
