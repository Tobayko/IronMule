"""W4MMA: IronMule's tensor-core kernels for GGUF Q4_K / Q6_K weights times 1-32 tokens, chosen on the GPU itself.

`native/kernels/w4mma.cu` holds a family of kernels that stream llama.cpp's own quant blocks through a multi-stage
shared-memory pipeline and multiply on mma.sync.m16n8k16 (fp16 in, fp32 accumulation). A variant fixes how the GPU is
addressed: warps per block, 16-row tiles per warp, super-blocks per pipeline stage, pipeline depth and the split of K
over blocks. This module compiles the family for the visible GPU, measures every variant on this model's own weight
matrices and token counts, checks each result against a float64 reference that decodes the format element by element,
and writes the fastest correct variant per (type, rows, columns, tokens) to a table. The library reads the table
(`IRONMULE_W4_TABLE`) and serves through llama.cpp's kg1 hook (`IRONMULE_KG_LIB`); the engine's own startup measurement
(`GgmlEngine.measure_kg`) then keeps it only for the token counts where the whole step got faster.

  python -m ironmule.w4_kernels --gguf MODEL.gguf --out DIR      # prints the library and table paths
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import fcntl
import tempfile
import time
from pathlib import Path
from typing import Any

from .kernel_gen import compile_cuda, compute_capability, fingerprint, nvcc_path, q4k_tensors

SOURCE = Path(__file__).resolve().parents[1] / "native" / "kernels" / "w4mma.cu"
if not SOURCE.is_file():
    from importlib.resources import files
    SOURCE = Path(str(files("ironmule_kernels").joinpath("w4mma.cu")))
TYPE_Q4_K, TYPE_Q6_K = 12, 14
# measured; every token count is served by the measurement of its tile count (8 tokens a tile). 24 stands for 17-24
# tokens (three tiles): without it the table had no entry there and those steps fell back to llama.cpp's kernels
TOKENS = (1, 8, 16, 24, 32)
KSPLITS = (1, 2, 4, 8)  # 8: long-K matrices with few output rows (down, 25600 -> 5120) at 32 tokens
ERROR_BOUND = 4e-3  # relative L2 error against float64; fp16 activations and weights give about 3e-4
VERSION = 2  # 2: W4R, weights repacked once into tile order
# A8T at tuning time (HX2, IRONMULE_A8=1): A8 (native/kernels/a8.cuh) against the dequantise + cuBLAS path it replaces,
# per Q4_K matrix, prompt-row range and output type; table lines "112 N K range f16 a8" (the library's own key)
TYPE_A8 = 112
A8_ROWS = (512, 2048, 6144)  # one measured row count per range the library keys on: <= 1024, <= 4096, more
A8_MIN_N = 2048  # the library leaves narrower matrices to cuBLAS (k, v: 0.63x on a T4)
A8_MARGIN = 0.97  # A8 serves where it was at least 3 % faster, as the library's live measurement decides
A8_ERROR_BOUND = 2e-2  # q8_1 activations (MMQ's numerics) give about 6e-3 on N(0, 1) against float64; broken is near 1


def dequant(raw: Any, kind: str, n_rows: int, k: int):
    """float64 [n_rows, k] of GGUF Q4_K or Q6_K bytes, decoded as ggml's dequantize_row_* does."""
    import numpy as np

    nb = k // 256
    if kind == "Q4_K":
        b = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(n_rows, nb, 144)
        d = b[..., 0:2].copy().view(np.float16).astype(np.float64)[..., 0]
        dmin = b[..., 2:4].copy().view(np.float16).astype(np.float64)[..., 0]
        sc = b[..., 4:16].astype(np.int64)
        qs = b[..., 16:144].astype(np.int64)
        scale = np.zeros((n_rows, nb, 8)); mins = np.zeros((n_rows, nb, 8))
        for j in range(8):
            if j < 4:
                s, m = sc[..., j] & 63, sc[..., j + 4] & 63
            else:
                s = (sc[..., j + 4] & 0xF) | ((sc[..., j - 4] >> 6) << 4)
                m = (sc[..., j + 4] >> 4) | ((sc[..., j] >> 6) << 4)
            scale[..., j], mins[..., j] = d * s, dmin * m
        out = np.zeros((n_rows, nb, 256))
        for grp in range(4):
            q = qs[..., 32 * grp:32 * grp + 32]
            out[..., 64 * grp:64 * grp + 32] = (q & 0xF) * scale[..., 2 * grp, None] - mins[..., 2 * grp, None]
            out[..., 64 * grp + 32:64 * grp + 64] = (q >> 4) * scale[..., 2 * grp + 1, None] - mins[..., 2 * grp + 1, None]
        return out.reshape(n_rows, k)
    if kind == "Q6_K":
        b = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(n_rows, nb, 210)
        ql, qh = b[..., 0:128].astype(np.int64), b[..., 128:192].astype(np.int64)
        sc = b[..., 192:208].view(np.int8).astype(np.float64)
        d = b[..., 208:210].copy().view(np.float16).astype(np.float64)[..., 0]
        out = np.zeros((n_rows, nb, 256))
        for half in range(2):
            l_ = ql[..., 64 * half:64 * half + 64]
            h_ = qh[..., 32 * half:32 * half + 32]
            s_ = sc[..., 8 * half:8 * half + 8]
            for l in range(32):
                i = l // 16
                q1 = ((l_[..., l] & 0xF) | (((h_[..., l] >> 0) & 3) << 4)) - 32
                q2 = ((l_[..., l + 32] & 0xF) | (((h_[..., l] >> 2) & 3) << 4)) - 32
                q3 = ((l_[..., l] >> 4) | (((h_[..., l] >> 4) & 3) << 4)) - 32
                q4 = ((l_[..., l + 32] >> 4) | (((h_[..., l] >> 6) & 3) << 4)) - 32
                base = 128 * half + l
                out[..., base] = d * s_[..., i] * q1
                out[..., base + 32] = d * s_[..., i + 2] * q2
                out[..., base + 64] = d * s_[..., i + 4] * q3
                out[..., base + 96] = d * s_[..., i + 6] * q4
        return out.reshape(n_rows, k)
    raise ValueError(kind)


def turing_lab() -> bool:
    """T4W: IRONMULE_W4_TURING=1 lets a Turing GPU (sm_75, Kaggle's T4) build and serve W4R through its m16n8k8 and
    plain-copy fallbacks, for correctness checks on a small model; not a performance configuration."""
    return os.environ.get("IRONMULE_W4_TURING") == "1"


def a8_wanted() -> bool:
    """IRONMULE_A8 as the library reads it (atoi, non-zero): A8 is opt-in until measured on the target GPU."""
    try:
        return int(os.environ.get("IRONMULE_A8", "0").strip() or 0) != 0
    except ValueError:
        return False


def a8_range(rows: int) -> int:
    """The prompt-row range a measured A8 choice covers, as the library keys it."""
    return 0 if rows <= 1024 else 1 if rows <= 4096 else 2


def build(out: Path, arch: str | None = None) -> Path:
    arch = arch or compute_capability()
    if arch is None or int(arch) < 80 and not (int(arch) >= 75 and turing_lab()):
        raise RuntimeError("W4MMA needs an Ampere or newer NVIDIA GPU (sm_80+)")
    lib = out / f"w4mma_sm{arch}_v{VERSION}_{source_digest()[:12]}.so"
    if not lib.exists():
        extra = ("-DIRONMULE_NO_MQ1",) if int(arch) < 80 else ()  # T4W: Marlin (MQ1) needs sm_80
        compile_cuda(SOURCE.read_text(), lib, arch, include=SOURCE.parent, libs=("-lcublas", *extra))  # IP1: cuBLAS
    return lib


def source_digest() -> str:
    """The kernel source and the headers it includes (A8's a8.cuh, MQ1's native/kernels/mq1)."""
    h = hashlib.sha256(SOURCE.read_bytes())
    a8 = SOURCE.parent / "a8.cuh"
    if a8.is_file():
        h.update(b"a8.cuh")
        h.update(a8.read_bytes())
    for path in sorted((SOURCE.parent / "mq1").rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cuh", ".hpp"):
            h.update(path.relative_to(SOURCE.parent).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def _lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.im_w4_variant_count.restype = ctypes.c_int
    lib.im_w4_variant.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.im_w4_bench.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long, ctypes.c_long,
                                ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
    lib.im_w4_bench.restype = ctypes.c_int
    return lib


def variants(lib) -> list[dict[str, int]]:
    out = []
    for i in range(lib.im_w4_variant_count()):
        v = (ctypes.c_int * 6)()
        lib.im_w4_variant(i, v)
        out.append({"id": i, "type": v[0], "warps": v[1], "ks": v[2], "nt": v[3], "pre": v[4]})
    return out


def tune(gguf: str, lib_path: Path, *, tokens=TOKENS, reps: int = 20, log=print, max_ref_rows: int = 4096,
         shapes=None, ksplits=KSPLITS, kinds=("Q4_K", "Q6_K")) -> dict:
    import numpy as np

    lib = _lib(lib_path)
    vs = variants(lib)
    rng = np.random.default_rng(0)
    entries, measured = [], []
    started = time.time()
    for kind, code in (("Q4_K", TYPE_Q4_K), ("Q6_K", TYPE_Q6_K)):
        if kind not in kinds:
            continue
        for (K, N), t in sorted(q4k_tensors(gguf, kind=kind).items()):
            if shapes is not None and (K, N) not in shapes:
                continue
            if N > 100000 and shapes is None and kind == "Q4_K":
                continue  # the token embedding is a row lookup, not a matmul; the Q6_K output matrix is tuned
            raw = np.ascontiguousarray(np.asarray(t["data"])).reshape(-1)
            wbytes = raw.nbytes
            copies = max(1, min(8, int(2e9 // max(1, wbytes))))  # beyond the 40 MB L2 cache
            ref_rows = min(N, max_ref_rows)
            bs = 144 if kind == "Q4_K" else 210
            wref = dequant(raw[:ref_rows * (K // 256) * bs], kind, ref_rows, K)
            x = rng.standard_normal((max(tokens), K)).astype(np.float32)
            for B in tokens:
                ref = x[:B].astype(np.float64) @ wref.T  # [B, ref_rows]
                y = np.zeros((B, N), dtype=np.float32)
                best = None
                for v in vs:
                    if v["type"] != code or v["nt"] != -(-B // 8):
                        continue
                    if v.get("pre") and os.environ.get("IRONMULE_W4_PRE") != "1":
                        continue  # PS (v12): a second copy of every matrix it serves; opt-in
                    for ks in ksplits:
                        if ks > 1 and (K // 256) < 2 * ks:
                            continue
                        us = ctypes.c_double()
                        rc = lib.im_w4_bench(v["id"], raw.ctypes.data, wbytes, N, K, x.ctypes.data, B, ks, copies,
                                             reps, ctypes.byref(us), y.ctypes.data)
                        err = None
                        timing = None
                        rejection = None
                        if rc:
                            rejection = "native_error"
                        else:
                            got = y[:, :ref_rows].astype(np.float64)
                            relative_error = float(np.linalg.norm(got - ref) / max(1e-30, np.linalg.norm(ref)))
                            if math.isfinite(relative_error):
                                err = relative_error
                            if math.isfinite(us.value) and us.value > 0:
                                timing = us.value
                            if err is None:
                                rejection = "nonfinite_output_error"
                            elif err > ERROR_BOUND:
                                rejection = "output_error_bound"
                            elif timing is None:
                                rejection = "invalid_timing"
                        row = {"type": code, "K": K, "N": N, "B": B, "variant": v["id"], "ksplit": ks, "rc": rc,
                               "us": timing, "rel_err": err, "rejection": rejection}
                        measured.append(row)
                        if rejection is None and (best is None or timing < best["us"]):
                            best = row
                if best is not None:
                    gbs = wbytes / best["us"] / 1e3
                    entries.append({**best, "gb_s": round(gbs, 1)})
                    log(json.dumps({"w4_tuned": entries[-1], "config": vs[best["variant"]]}), flush=True)
    return {"version": VERSION, "fingerprint": fingerprint(), "entries": entries, "measured": measured,
            "tune_s": round(time.time() - started, 1), "error_bound": ERROR_BOUND}


def _a8_lib(path: Path):
    lib = ctypes.CDLL(str(path))
    if not hasattr(lib, "im_a8_bench"):
        return None
    lib.im_a8_bench.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long, ctypes.c_long, ctypes.c_void_p,
                                ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
    lib.im_a8_bench.restype = ctypes.c_int
    return lib


def tune_a8(gguf: str, lib_path: Path, *, rows=A8_ROWS, rounds: int = 3, reps: int = 3, log=print, shapes=None,
            check_rows: int = 64, max_ref_rows: int = 4096) -> dict:
    """A8T at tuning time (HX2): each Q4_K matrix of this model at least A8_MIN_N rows wide, at each prompt-row range
    and with float and fp16 output, through A8 and through dequantise + cuBLAS on this GPU (the library's im_a8_bench).
    A8 is chosen where it was at least 3 % faster and its output stayed within A8_ERROR_BOUND of float64; any failed
    or invalid measurement chooses cuBLAS. Every measurement, chosen or not, is returned for the receipt."""
    import numpy as np

    lib = _a8_lib(lib_path)
    if lib is None:
        return {"measured": [], "error_bound": A8_ERROR_BOUND}
    rng = np.random.default_rng(0)
    measured = []
    started = time.time()
    for (K, N), t in sorted(q4k_tensors(gguf, kind="Q4_K").items()):
        if N < A8_MIN_N or N > 100000 or N % 16 or K % 256 or (shapes is not None and (K, N) not in shapes):
            continue  # beyond 100000 rows: the token embedding, a row lookup
        raw = np.ascontiguousarray(np.asarray(t["data"])).reshape(-1)
        ref_rows = min(N, max_ref_rows)
        wref = dequant(raw[:ref_rows * (K // 256) * 144], "Q4_K", ref_rows, K)
        x = rng.standard_normal((check_rows, K)).astype(np.float32)
        ref = x.astype(np.float64) @ wref.T
        y = np.zeros((check_rows, N), dtype=np.float32)
        for B in rows:
            for f16 in (0, 1):
                a8_ms, cublas_ms = ctypes.c_double(), ctypes.c_double()
                y[:] = np.nan
                rc = lib.im_a8_bench(raw.ctypes.data, raw.nbytes, N, K, x.ctypes.data, check_rows, B, f16, rounds,
                                     reps, ctypes.byref(a8_ms), ctypes.byref(cublas_ms), y.ctypes.data)
                err = None
                if rc == 0:
                    e = float(np.linalg.norm(y[:, :ref_rows] - ref) / max(1e-30, float(np.linalg.norm(ref))))
                    err = e if math.isfinite(e) else None
                timed = rc == 0 and all(math.isfinite(v.value) and v.value > 0 for v in (a8_ms, cublas_ms))
                if rc:
                    rejection = "native_error"
                elif err is None:
                    rejection = "nonfinite_output_error"
                elif err > A8_ERROR_BOUND:
                    rejection = "output_error_bound"
                else:
                    rejection = None if timed else "invalid_timing"
                row = {"N": N, "K": K, "B": B, "range": a8_range(B), "f16": f16, "rc": rc,
                       "a8_ms": round(a8_ms.value, 4) if timed else None,
                       "cublas_ms": round(cublas_ms.value, 4) if timed else None, "rel_err": err,
                       "rejection": rejection}
                row["a8"] = rejection is None and a8_ms.value < A8_MARGIN * cublas_ms.value
                measured.append(row)
                log(json.dumps({"a8_tuned": row}), flush=True)
    return {"measured": measured, "error_bound": A8_ERROR_BOUND, "tune_s": round(time.time() - started, 1)}


def table_lines(result: dict) -> str:
    """Every token count 1-32 gets the variant measured at the nearest larger measured count of its tile count."""
    best = {(e["type"], e["N"], e["K"], e["B"]): e for e in result["entries"]}
    lines = []
    shapes = sorted({(e["type"], e["N"], e["K"]) for e in result["entries"]})
    for code, n, k in shapes:
        measured_b = sorted(b for (c, nn, kk, b) in best if (c, nn, kk) == (code, n, k))
        for tok in range(1, 33):
            cand = [b for b in measured_b if b >= tok and -(-b // 8) == -(-tok // 8)]
            if not cand:
                continue
            e = best[(code, n, k, cand[0])]
            lines.append(f"{code} {n} {k} {tok} {e['variant']} {e['ksplit']}")
    for row in (result.get("a8") or {}).get("measured", []):  # A8T: the measured choice, cuBLAS where it failed
        lines.append(f"{TYPE_A8} {row['N']} {row['K']} {row['range']} {row['f16']} {int(row['a8'] is True)}")
    return "\n".join(lines) + "\n"


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure(gguf: str, cache: Path, log=print) -> tuple[Path, Path] | None:
    """The library and table for this GPU, compiler and GGUF, tuned once and reused."""
    from .ggml_engine import file_sha256

    if nvcc_path() is None:
        return None
    arch = compute_capability()
    if arch is None or int(arch) < 80 and not (int(arch) >= 75 and turing_lab()):
        return None
    fp = fingerprint()
    if not fp.get("driver") or not fp.get("nvcc") or len(fp.get("devices", [])) != 1:
        return None
    binding = {"fp": fp, "gguf": file_sha256(gguf), "v": VERSION, "src": source_digest(),
               "tuner": file_sha256(__file__), "a8": a8_wanted()}
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:24]
    directory = cache / key
    cache.mkdir(parents=True, exist_ok=True)
    lib, table, record = (directory / name for name in ("kernel.so", "dispatch.table", "measurement.json"))
    # Keep the lock outside the directory. Readers and writers always lock the same inode.
    with (cache / f".{key}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            saved = json.loads(record.read_text())
            if saved["binding"] == binding:
                if saved.get("outcome") == "rejected":
                    return None
                if (saved["outcome"] == "built" and saved["measurement"]["entries"]
                        and saved["binary"] == file_sha256(str(lib)) and saved["table"] == file_sha256(str(table))):
                    return lib, table
        except (OSError, KeyError, TypeError, ValueError):
            pass
        with tempfile.TemporaryDirectory(dir=cache, prefix=f".{key}-") as tmp:
            work = Path(tmp)
            bundle = work / "bundle"
            bundle.mkdir()
            candidate = build(work, arch)
            result = tune(gguf, candidate, log=log)
            if binding["a8"] and result["entries"]:
                result["a8"] = tune_a8(gguf, candidate, log=log)
            if fingerprint() != fp or file_sha256(gguf) != binding["gguf"]:
                raise RuntimeError("CUDA device, compiler or GGUF changed during W4 calibration")
            passed = bool(result["entries"])
            summary = {"binding": binding, "outcome": "built" if passed else "rejected", "measurement": result}
            if passed:
                dispatch = bundle / table.name
                dispatch.write_text(table_lines(result))
                summary.update(binary=file_sha256(str(candidate)), table=file_sha256(str(dispatch)))
                os.replace(candidate, bundle / lib.name)
            (bundle / record.name).write_text(json.dumps(summary, allow_nan=False))
            for artifact in bundle.iterdir():
                with artifact.open("rb") as fp_artifact:
                    os.fsync(fp_artifact.fileno())
            _sync_directory(bundle)
            # A complete generation becomes visible at once. Invalidate an old corrupt bundle only
            # after the new receipt has serialized and all its files have been flushed.
            previous = work / "previous"
            if directory.exists():
                os.replace(directory, previous)
            try:
                os.replace(bundle, directory)
            except OSError:
                if previous.exists():
                    os.replace(previous, directory)
                raise
            _sync_directory(cache)
        return (lib, table) if passed else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gguf", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quick", help="K:N,K:N shapes; tunes only those (1, 8, 32 tokens) and prints, no table")
    a = p.parse_args(argv)
    if a.quick:
        shapes = {tuple(int(v) for v in s.split(":")) for s in a.quick.split(",")}
        lib = build(a.out)
        res = tune(a.gguf, lib, tokens=(1, 8, 32), shapes=shapes)
        best = {}
        for r in res["measured"]:
            if r["rejection"] is None:
                k = (r["type"], r["K"], r["N"], r["B"])
                best.setdefault(k, []).append(r)
        for k, rows in sorted(best.items()):
            rows.sort(key=lambda r: r["us"])
            print(k, [(r["variant"], r["ksplit"], r["us"]) for r in rows[:3]], flush=True)
        return 0
    got = ensure(a.gguf, a.out)
    if got is None:
        print("no CUDA toolkit or GPU older than sm_80")
        return 1
    print(f"export IRONMULE_KG_LIB={got[0]} IRONMULE_W4_TABLE={got[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
