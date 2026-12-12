"""W4MMA: IronMule's tensor-core kernels for GGUF Q4_K / Q6_K weights times 1-32 tokens, chosen on the GPU itself.

`native/kernels/w4mma.cu` holds a family of kernels that stream llama.cpp's own quant blocks through a multi-stage
shared-memory pipeline and multiply on mma.sync.m16n8k16 (fp16 in, fp32 accumulation). A variant fixes how the GPU is
addressed: warps per block, 16-row tiles per warp, super-blocks per pipeline stage, pipeline depth and the split of K
over blocks. Dequantize-once variants skip activation sums. This module compiles the family for the visible GPU, measures every variant on this model's own weight
matrices and token counts, checks each result against a float64 reference that decodes the format element by element,
and writes the fastest confirmed variant per (type, rows, columns, tokens) to a table. The library reads the table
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
from statistics import median
from typing import Any

from .kernel_gen import _qualified_measurement, compile_cuda, compute_capability, fingerprint, nvcc_path, q4k_tensors

SOURCE = Path(__file__).resolve().parents[1] / "native" / "kernels" / "w4mma.cu"
if not SOURCE.is_file():
    from importlib.resources import files
    SOURCE = Path(str(files("ironmule_kernels").joinpath("w4mma.cu")))
TYPE_Q4_K, TYPE_Q6_K = 12, 14
TOKENS = (1, 8, 16, 24, 32)  # measured; every token count is served by the measurement of its tile count
KSPLITS = (1, 2, 4, 8)  # 8: long-K matrices with few output rows (down, 25600 -> 5120) at 32 tokens
ERROR_BOUND = 4e-3  # relative L2 error against float64; fp16 activations and weights give about 3e-4
VERSION = 3  # Reuse a packed matrix across candidates and confirm finalists on the GPU.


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


def build(out: Path, arch: str | None = None) -> Path:
    arch = arch or compute_capability()
    if arch is None or int(arch) < 80:
        raise RuntimeError("W4MMA needs an Ampere or newer NVIDIA GPU (sm_80+)")
    lib = out / f"w4mma_sm{arch}_v{VERSION}_{source_digest()[:12]}.so"
    if not lib.exists():
        compile_cuda(SOURCE.read_text(), lib, arch, include=SOURCE.parent)
    return lib


def source_digest() -> str:
    """The kernel source and the MQ1 headers it includes (native/kernels/mq1)."""
    h = hashlib.sha256(SOURCE.read_bytes())
    for path in sorted((SOURCE.parent / "mq1").rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cuh", ".hpp"):
            h.update(path.relative_to(SOURCE.parent).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def _lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.im_w4_variant_count.restype = ctypes.c_int
    lib.im_w4_l2_bytes.restype = ctypes.c_int
    lib.im_w4_variant.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.im_w4_variant.restype = None
    lib.im_w4_bench.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long, ctypes.c_long,
                                ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
    lib.im_w4_bench.restype = ctypes.c_int
    lib.im_w4_prepare.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_long,
                                  ctypes.c_int]
    lib.im_w4_prepare.restype = ctypes.c_int
    lib.im_w4_measure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_int, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
    lib.im_w4_measure.restype = ctypes.c_int
    lib.im_w4_release.argtypes = [ctypes.c_void_p]
    lib.im_w4_release.restype = None
    return lib


def variants(lib) -> list[dict[str, int]]:
    out = []
    for i in range(lib.im_w4_variant_count()):
        v = (ctypes.c_int * 6)()
        lib.im_w4_variant(i, v)
        out.append({"id": i, "type": v[0], "warps": v[1], "ks": v[2], "nt": v[3], "mq1": v[4],
                    "half_only": bool(v[5])})
    return out


def _copies(l2_bytes: int, staging_bytes: int, packed_bytes: int) -> int:
    """Aim for 125% of L2 with at least two rotating copies. Include staging in the 2 GB workspace budget."""
    target = max(2, math.ceil(1.25 * l2_bytes / packed_bytes)) if l2_bytes > 0 else 8
    # Large output matrices can require more than the budget for even one copy.
    return max(1, min(32, target, (2_000_000_000 - staging_bytes) // packed_bytes))


def _reference(raw, kind, n_rows, k, x):
    """Keep the decoded float64 working set bounded even for long down projections."""
    import numpy as np

    row_bytes = (k // 256) * (144 if kind == "Q4_K" else 210)
    x64 = x.astype(np.float64)
    ref = np.empty((len(x), n_rows), dtype=np.float64)
    for start in range(0, n_rows, 128):
        stop = min(start + 128, n_rows)
        block = raw[start * row_bytes:stop * row_bytes]
        ref[:, start:stop] = x64 @ dequant(block, kind, stop - start, k).T
    return ref


def _eligible(row: dict) -> bool:
    return (row["us"] is not None and row["rel_err"] is not None
            and _qualified_measurement(row["rc"], row["us"], row["rel_err"], ERROR_BOUND))


def _race(lib, trial, candidates, shape, reps, ref, measured):
    """Check all legal variants, then recheck the three leaders twice in opposite orders on this card."""
    import numpy as np

    y = np.empty((shape["B"], shape["N"]), dtype=np.float32)
    norm = max(1e-30, math.sqrt(np.einsum("ij,ij->", ref, ref)))

    def measure(pair, run):
        variant, split = pair
        us = ctypes.c_double()
        rc = lib.im_w4_measure(trial, variant, shape["B"], split, reps, ctypes.byref(us), y.ctypes.data)
        err = None
        if rc == 0 and np.isfinite(y).all():
            delta = y[:, :ref.shape[1]] - ref
            relative = math.sqrt(np.einsum("ij,ij->", delta, delta)) / norm
            if math.isfinite(relative):
                err = relative
        row = {**shape, "variant": variant, "ksplit": split, "rc": rc, "round": run,
               "us": us.value if rc == 0 and math.isfinite(us.value) else None, "rel_err": err}
        measured.append(row)
        return row

    trials = {pair: [measure(pair, 0)] for pair in candidates}
    valid = [pair for pair, rows in trials.items() if _eligible(rows[0])]
    leaders = sorted(valid, key=lambda pair: trials[pair][0]["us"])[:3]
    for run, order in enumerate((reversed(leaders), leaders), 1):
        for pair in order:
            rows = trials[pair]
            if _eligible(rows[-1]):
                rows.append(measure(pair, run))
    confirmed = []
    for pair in leaders:
        rows = trials[pair]
        if len(rows) == 3 and all(map(_eligible, rows)):
            confirmed.append({**shape, "variant": pair[0], "ksplit": pair[1], "rc": 0,
                              "us": median(row["us"] for row in rows),
                              "rel_err": max(row["rel_err"] for row in rows)})
    return min(confirmed, key=lambda row: row["us"], default=None)


def tune(gguf: str, lib_path: Path, *, tokens=TOKENS, reps: int = 20, log=print, max_ref_rows: int = 4096,
         shapes=None, ksplits=KSPLITS, kinds=("Q4_K", "Q6_K")) -> dict:
    import numpy as np

    if max_ref_rows < 1 or reps < 1 or not tokens or any(not 1 <= b <= 32 for b in tokens):
        raise ValueError("W4 calibration requires a reference, positive repetitions and token counts in 1..32")
    lib = _lib(lib_path)
    vs = variants(lib)
    l2_bytes = lib.im_w4_l2_bytes()
    rng = np.random.default_rng(0)
    entries, measured = [], []
    started = time.monotonic()
    for kind, code in (("Q4_K", TYPE_Q4_K), ("Q6_K", TYPE_Q6_K)):
        if kind not in kinds:
            continue
        for (K, N), t in sorted(q4k_tensors(gguf, kind=kind).items()):
            if shapes is not None and (K, N) not in shapes:
                continue
            if N > 100000 and shapes is None and kind == "Q4_K":
                continue  # the token embedding is a row lookup, not a matmul; the Q6_K output matrix is tuned
            raw = np.ascontiguousarray(t["data"]).view(np.uint8).reshape(-1)
            wbytes = raw.nbytes
            x = rng.standard_normal((max(tokens), K)).astype(np.float32)
            ref = _reference(raw, kind, min(N, max_ref_rows), K, x)
            best = {}
            # Never keep MQ1's other weight layout beside W4R during tuning.
            for mq1 in (0, 1):
                if mq1 and (code != TYPE_Q4_K or N % 64 or os.environ.get("IRONMULE_MQ1") != "1"):
                    continue
                # W4R pads to 16 rows. MQ1 carries 4-bit values and two fp16 parameters per group of 32.
                tile_bytes = 2304 if code == TYPE_Q4_K else 3584
                packed = N * K * 5 // 8 if mq1 else (N + 15) // 16 * (K // 256) * tile_bytes
                staging = wbytes + (packed if mq1 else 0) + len(x) * (K + N) * 4
                copies = _copies(l2_bytes, staging, packed)
                trial = ctypes.c_void_p()
                rc = lib.im_w4_prepare(ctypes.byref(trial), code, mq1, raw.ctypes.data, wbytes, N, K,
                                       x.ctypes.data, len(x), copies)
                if rc or not trial.value:
                    raise RuntimeError(f"W4 preparation failed for {kind} {K}x{N} (mq1={mq1}, rc={rc})")
                try:
                    for B in tokens:
                        candidates = [(v["id"], ks) for v in vs for ks in ksplits
                                      if v["type"] == code and v["nt"] == (B + 7) // 8 and v["mq1"] == mq1
                                      and (ks == 1 or (not mq1 and K // 256 >= 2 * ks))]
                        shape = {"type": code, "K": K, "N": N, "B": B, "copies": copies, "packed_bytes": packed}
                        row = _race(lib, trial, candidates, shape, reps, ref[:B], measured)
                        if row is not None and (B not in best or row["us"] < best[B]["us"]):
                            best[B] = row
                finally:
                    lib.im_w4_release(trial)
            for row in best.values():
                config = vs[row["variant"]]
                entries.append({**row, "half_only": config["half_only"], "gb_s": round(wbytes / row["us"] / 1e3, 1)})
                log(json.dumps({"w4_tuned": entries[-1], "config": config}), flush=True)
    return {"version": VERSION, "fingerprint": fingerprint(), "entries": entries, "measured": measured,
            "l2_bytes": l2_bytes or None, "tune_s": round(time.monotonic() - started, 1), "error_bound": ERROR_BOUND}


def table_lines(result: dict) -> str:
    """Interpolate only untested widths from the next successful width in the same tile."""
    best = {(e["type"], e["N"], e["K"], e["B"]): e for e in result["entries"]}
    rejected = {(e["type"], e["N"], e["K"], e["B"]) for e in result.get("measured", ())} - best.keys()
    lines = []
    shapes = sorted({(e["type"], e["N"], e["K"]) for e in result["entries"]})
    for code, n, k in shapes:
        measured_b = sorted(b for (c, nn, kk, b) in best if (c, nn, kk) == (code, n, k))
        for tok in range(1, 33):
            if (code, n, k, tok) in rejected:
                continue  # An explicit failure, e.g. B=1, beats an extrapolation from B=8.
            cand = [b for b in measured_b if b >= tok and -(-b // 8) == -(-tok // 8)]
            if not cand:
                continue
            e = best[(code, n, k, cand[0])]
            lines.append(f"{code} {n} {k} {tok} {e['variant']} {e['ksplit']}")
    return "\n".join(lines) + "\n"


def _record_digest(summary: dict) -> str:
    """Bind the complete race and decision to the published binary and dispatch digests."""
    return hashlib.sha256(json.dumps(summary, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ensure(gguf: str, cache: Path, log=print) -> tuple[Path, Path] | None:
    """The library and table for this GPU, compiler and GGUF, tuned once and reused."""
    from .ggml_engine import file_sha256

    if nvcc_path() is None:
        return None
    arch = compute_capability()
    if arch is None or int(arch) < 80:
        return None
    fp = fingerprint()
    devices = fp.get("devices")
    if (not fp.get("driver") or not fp.get("nvcc") or fp.get("cc") != arch
            or not isinstance(devices, list) or len(devices) != 1 or not isinstance(devices[0], dict)
            or not devices[0].get("uuid") or devices[0].get("cc", arch) != arch):
        return None
    binding = {"fp": fp, "gguf": file_sha256(gguf), "v": VERSION, "src": source_digest(),
               "tuner": file_sha256(__file__), "mq1": os.environ.get("IRONMULE_MQ1") == "1"}
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:24]
    directory = cache / key
    directory.mkdir(parents=True, exist_ok=True)
    lib, table, record = (directory / name for name in ("kernel.so", "dispatch.table", "measurement.json"))
    with (directory / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            saved = json.loads(record.read_text())
            if saved["binding"] == binding and saved.pop("sha256") == _record_digest(saved):
                if saved.get("outcome") == "rejected":
                    return None
                if (saved.get("outcome") == "built" and saved["binary"] == file_sha256(str(lib))
                        and saved["table"] == file_sha256(str(table))):
                    return lib, table
        except (OSError, KeyError, TypeError, ValueError):
            pass
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            work = Path(tmp)
            candidate = build(work, arch)
            result = tune(gguf, candidate, log=log)
            if (result.get("fingerprint", fp) != fp or fingerprint() != fp or file_sha256(gguf) != binding["gguf"]
                    or (os.environ.get("IRONMULE_MQ1") == "1") != binding["mq1"]):
                raise RuntimeError("CUDA device, compiler, GGUF or MQ1 setting changed during W4 calibration")
            passed = bool(result["entries"])
            # A failed launch or invalid clock is not evidence against a kernel on the next startup.
            transient = any(r["rc"] != 0 or r["us"] is None or r["us"] <= 0 or r["rel_err"] is None
                            for r in result.get("measured", ()))
            outcome = "built" if passed else "incomplete" if transient else "rejected"
            summary = {"binding": binding, "outcome": outcome, "measurement": result}
            if passed:
                dispatch = work / "dispatch.table"
                dispatch.write_text(table_lines(result))
                summary.update(binary=file_sha256(str(candidate)), table=file_sha256(str(dispatch)))
                os.replace(candidate, lib)
                os.replace(dispatch, table)
            summary["sha256"] = _record_digest(summary)
            log_file = work / "measurement.json"
            log_file.write_text(json.dumps(summary, allow_nan=False))
            os.replace(log_file, record)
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
            if r["round"] == 0 and _eligible(r):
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
