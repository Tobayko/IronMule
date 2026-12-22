"""Private SM86 MMVQ laboratory. CPU equality is a prerequisite, never a GPU result."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROWS, K = 8192, 2048
WIDTHS = (2, 3, 4)
SEEDS = (0, 1, 2)
ARMS = ("stock", "warp-owner", "aligned-pair")
GRID = (4096, 1, 1, 32, 4, 1, 0)
SOURCE = Path(__file__).with_name("dense_oracle.cu")
PIN = "94aedf27f799cf3278844bea52a50bd4291706cff881b3001786f12165c336ad"
BOUNDARY = b"// Dedicated MoE multi-token kernel."
HEADERS = "b35eb8803be3b1dd7d3c1871ed14d553e36e6f4ed9dd0a5e3b6a89414efd6bae"
FLAGS = ("-std=c++17", "-O3", "-arch=sm_86", "-DGGML_USE_CUDA", "-Iinclude", "-Isrc", "-DNDEBUG",
         "-DGGML_CUDA_USE_GRAPHS", "-use_fast_math", "-extended-lambda", "-Xcompiler=-fPIC")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _mix(x):
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def _values(start, count, salt):
    """Generate mathematical signed bytes and scales independently of the packed ABI."""
    q = _mix(np.arange(start * 32, (start + count) * 32, dtype=np.uint32) ^ np.uint32(salt))
    codes = (q.astype(np.uint8) ^ 128).view(np.int8)
    h = _mix(np.arange(start, start + count, dtype=np.uint32) ^ np.uint32(salt ^ 0x165667b1))
    scales = np.ldexp((1 + (h & 7)).astype(np.float32), ((h >> 8) & 7).astype(np.int32) - 13)
    return codes.reshape(-1, 64, 4, 8), scales.reshape(-1, 64)


def _reduce(contributions):
    # The low half of K and the high half contribute to the same 128 lanes.
    # Combine the four warps in stock order before the XOR shuffle tree.
    lanes = contributions.reshape(*contributions.shape[:2], 2, 4, 32)
    warps = lanes[:, :, 0] + lanes[:, :, 1]
    result = warps[:, :, 0].copy()
    for warp in range(1, 4):
        result += warps[:, :, warp]
    for stride in (16, 8, 4, 2, 1):
        result = result[:, :, :stride] + result[:, :, stride:]
    return result[:, :, 0]


@lru_cache(maxsize=9, typed=True)
def _reference(width, seed):
    salt = (0x9e3779b9 * (seed + 1) ^ 0x85ebca6b * width) & 0xffffffff
    y, dy = _values(0, width * 64, salt ^ 0xc2b2ae35)
    result = np.empty((width, ROWS), dtype="<f4")
    for start in range(0, ROWS, 512):
        x, dx = _values(start * 64, 512 * 64, salt)
        # Each signed DP4A group has eight terms. Both FP16 scales have
        # significands <=8 so the scaled dot fits into 24 bits before addition.
        dots = np.einsum("rbqi,wbqi->wrbq", x, y, dtype=np.int32, optimize=False)
        scaled = dots.astype(np.float32) * (dy[:, None, :] * dx)[..., None]
        result[:, start:start+512] = _reduce(scaled)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite dense reference")
    return result.tobytes()


def expected(width: int, seed: int) -> np.ndarray:
    """Immutable little-endian FP32 reference indexed by output column, then row."""
    if type(width) is not int or width not in WIDTHS or type(seed) is not int or seed not in SEEDS:
        raise ValueError("invalid dense workload")
    return np.frombuffer(_reference(width, seed), dtype="<f4").reshape(width, ROWS)


def check(raw: bytes, width: int, seed: int) -> None:
    if type(raw) is not bytes or raw != expected(width, seed).tobytes():
        raise ValueError("dense MMVQ output differs bitwise from the CPU reference")


WORKER = "8d1f4759de4c0f5baf9dad6a24d977619c17805361e64444325741571dfe00ce"


def _code(cubin, mode):
    """Hash the exact three device text sections compiled for this arm."""
    from . import cuda_check

    cuda_check._check_cubin(cubin, 86)
    table, = struct.unpack_from("<Q", cubin, 40)
    size, count, string_index = struct.unpack_from("<HHH", cubin, 58)
    if mode not in ARMS or size != 64 or not 0 < string_index < count or table + count * size > len(cubin):
        raise ValueError("invalid dense section table")

    def section(i):
        start, length = struct.unpack_from("<QQ", cubin, table + size*i + 24)
        if not length or start + length > len(cubin):
            raise ValueError("truncated dense section")
        return cubin[start:start + length]

    names = section(string_index)
    pattern = (".text._Z13mul_mat_vec_qIL9ggml_type8ELi{}ELb0ELb0ELb0EEvPKvS2_PKi31"
               "ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj" if mode == "stock" else
               ".text._Z13im_dense_mmvqILi{}EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS6_jjjS6_jjjj")
    expected_names = {pattern.format(n).encode(): str(n) for n in WIDTHS}
    code = {}
    for i in range(count):
        start, = struct.unpack_from("<I", cubin, table + size*i)
        name = names[start:names.index(b"\0", start)]
        if name.startswith(b".text."):
            if name not in expected_names or expected_names[name] in code:
                raise ValueError("unexpected dense device symbol")
            code[expected_names[name]] = _sha(section(i))
    if len(code) != len(WIDTHS):
        raise ValueError("incomplete dense dispatch")
    return code


def build(root: Path, tree: Path):
    """Cross-compile in a fresh private directory and compare 27 native CPU frames."""
    from . import layout_lab, profile_dense

    compiler = shutil.which("nvcc")
    if compiler is None:
        raise RuntimeError("NVCC missing")
    source = tree / "ggml/src/ggml-cuda/mmvq.cu"
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 1 << 20:
        raise ValueError("invalid dense MMVQ source")
    stock, worker = source.read_bytes(), SOURCE.read_bytes()
    if (_sha(stock) != PIN or _sha(worker) != WORKER or layout_lab.HEADERS != HEADERS
            or layout_lab.SERVICE_FLAGS != FLAGS or ARMS != ("stock", *profile_dense.MODES)):
        raise ValueError("changed dense compilation inputs")
    headers = layout_lab._headers(tree)
    root = root.absolute()
    root.mkdir(mode=0o700, exist_ok=False)
    arms, fixtures, hashes = {}, {}, set()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        job = Path(temp)
        for name, blob in headers.items():
            dest = job / name
            dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            dest.write_bytes(blob)
        (job / SOURCE.name).write_bytes(worker)
        version = layout_lab._run([compiler, "--version"], job, timeout=15).decode().splitlines()[-1]
        for mode in ARMS:
            unit = profile_dense.generate(stock, mode)
            if unit.count(BOUNDARY) != 1:
                raise ValueError("ambiguous dense template boundary")
            (job / "src/ggml-cuda/mmvq.cu").write_bytes(unit.partition(BOUNDARY)[0])
            flags = [compiler, *FLAGS, "-DIM_DENSE_CANDIDATE=" + str(int(mode != "stock")), SOURCE.name]
            layout_lab._run([*flags, "--cubin", "-o", "probe.cubin"], job, timeout=120)
            code = _code((job / "probe.cubin").read_bytes(), mode)
            if len(set(code.values())) != 3 or hashes.intersection(code.values()):
                raise ValueError("repeated dense device code")
            hashes.update(code.values())
            layout_lab._run([*flags, "-o", mode], job, timeout=120)
            arms[mode] = {"binary": _sha((job / mode).read_bytes()), "unit": _sha(unit), "device_code": code}
            for width in WIDTHS:
                for seed in SEEDS:
                    data = layout_lab._run([job / mode, "--host", str(width), str(seed)], job, timeout=15)
                    check(data, width, seed)
                    key = f"{width}-{seed}"
                    if mode == "stock":
                        fixtures[key] = _sha(data)
                        (root / f"{key}.host").write_bytes(data)
                    elif _sha(data) != fixtures[key]:
                        raise ValueError("native dense references diverged")
            (job / mode).rename(root / mode)
    spec = {"nvcc": version, "headers": HEADERS, "worker": WORKER, "flags": list(FLAGS),
            "arms": arms, "fixtures": fixtures}
    (root / "build.json").write_bytes(_encode(spec))
    return spec
