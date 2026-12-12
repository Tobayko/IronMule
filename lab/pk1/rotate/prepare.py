"""Build and tune the optional packed prefill experiment on one local A100 80GB."""

from __future__ import annotations

import argparse
import ctypes
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEMM = HERE.parent / "gemm"
ROWS = "224 240 264 420 441 444 480 512 513 960 1056 1600 1644 6400 6576"
SETTINGS = {
    "IRONMULE_ROTATE": "1",
    "IRONMULE_CUBLAS_MIN_ROWS": "128",
    "IRONMULE_GROUP_DRAFT": "1",
    "IRONMULE_GROUP_TAIL": "1",
    "IRONMULE_EARLY_PREFILL": "0",
    "IRONMULE_GGML_MAX_SEQS": "32",
    "IRONMULE_GGML_GATHER_BURST_QUIET_MS": "25",
    "IRONMULE_GGML_SEQ_CTX": "2048",
    "IRONMULE_ADMISSION_LEARN": "0",
}
PROFILES = {
    "rotate": {},
    "swift": {"IRONMULE_ROTATE": "8", "IRONMULE_GGML_SEQ_CTX": "1280",
              "IRONMULE_GGML_PREFIX_REUSE": "0", "IRONMULE_GGML_GATHER_BURST_QUIET_MS": "20"},
    "chat": {"IRONMULE_ROTATE": "4", "IRONMULE_GGML_SEQ_CTX": "1280", "IRONMULE_CUBLAS_MIN_ROWS": "256"},
    "balanced": {"IRONMULE_ROTATE": "7", "IRONMULE_GGML_SEQ_CTX": "1280"},
    "wide": {"IRONMULE_ROTATE": "5"},
    "bounded": {"IRONMULE_ROTATE": "6", "IRONMULE_GGML_PREFIX_REUSE": "0"},
    "short": {"IRONMULE_ROTATE": "4", "IRONMULE_GGML_SEQ_CTX": "1280"},
}


def preflight() -> Path:
    sys.path.insert(0, str(ROOT))
    try:
        from ironmule.kernel_gen import _visible_cuda_devices, cuda_compiler_for
    except ImportError as exc:
        raise RuntimeError(f"Install IronMule with its dependencies in this interpreter ({exc}).") from exc

    if sys.platform != "linux":
        raise RuntimeError("This trial requires Linux.")
    devices = _visible_cuda_devices()
    # Both rotated weight caches together require another 15.6 GiB beyond model and KV.
    gpu = devices[0] if len(devices) == 1 else {}
    name = gpu.get("name", "").upper()
    if "A100" not in name or "MIG" in name or gpu.get("cc") != "80":
        raise RuntimeError("Expose exactly one full A100 80GB with CUDA_VISIBLE_DEVICES and check the CUDA driver.")
    memory = ctypes.c_size_t()
    cuda = ctypes.CDLL("libcuda.so.1")
    if cuda.cuDeviceTotalMem_v2(ctypes.byref(memory), 0) or memory.value < 64 * 2**30:
        raise RuntimeError("This trial needs an A100 80GB for Qwen3 32B, both rotation caches and KV.")
    for tool in ("cmake", "patch"):
        if not shutil.which(tool):
            raise RuntimeError(f"Install {tool} before building.")
    compiler = cuda_compiler_for(["80"])
    if not compiler:
        raise RuntimeError("Install a CUDA toolkit with nvcc support for sm_80.")
    return Path(compiler).resolve()


def calibrate() -> None:
    """Run in a new interpreter so the loader sees the same search path as the worker."""
    from ironmule.prefill_trial import counters

    if os.environ.get("IRONMULE_LT_LIB"):
        tune = ctypes.CDLL(os.environ["IRONMULE_LT_LIB"]).ironmule_lt_tune
        tune.argtypes, tune.restype = [ctypes.c_char_p], ctypes.c_int
        plan = Path(os.environ["IRONMULE_LT_PLAN"])
        status = tune(os.fsencode(plan))
        if status:
            raise SystemExit(f"cuBLASLt calibration failed (status {status}).")
        plan.chmod(0o600)
        rows = plan.read_text().splitlines()[1:]
        if not any(int(row.split()[3]) for row in rows):
            raise SystemExit("No cuBLASLt algorithm beat the control. Keep the standard build.")
    # Load the requested native counters. Qualification later requires actual dispatch.
    before = counters()
    if not before or any(before.values()):
        raise SystemExit("Could not verify the prefill trial counters.")


def prepare(out: Path, jobs: int, dry_run: bool, profile: str = "rotate") -> None:
    if profile in ("short", "bounded"):
        print(f"Research only. The {profile} profile failed a factual check at 32 clients.", file=sys.stderr)
    if out.exists() or out.is_symlink():
        raise ValueError(f"{out} already exists. Choose a new output directory.")
    if ":" in str(out):
        raise ValueError("Choose a path without ':' for LD_LIBRARY_PATH.")
    if dry_run:
        print("Dry run. Skipping GPU checks, downloads, writes, compilation and tuning.")
        compiler = Path("nvcc")
    else:
        compiler = preflight()
        out.mkdir(mode=0o700, parents=True)

    def run(*cmd, env=None) -> None:
        args = [str(x) for x in cmd]
        print("$ " + shlex.join(args), flush=True)
        if not dry_run:
            subprocess.run(args, cwd=ROOT, env=env, check=True)

    native_env = out / "native.env"
    run(sys.executable, ROOT / "tools/build_ggml.py", "--dest", out / "ggml", "--cuda", "80",
        "--jobs", jobs, "--env-file", native_env)
    if dry_run:
        bindings = out / "ggml/ironmule/cuda/llama_cpp_python-VERSION"
        lib = bindings / "vendor/llama.cpp/build/bin"
    else:
        # Read the two quoted exports without evaluating shell code or pinning a vendor version.
        exports = shlex.split(native_env.read_text())
        native = dict(token.split("=", 1) for token in exports if token != "export")
        bindings = Path(native["IRONMULE_GGML_BINDINGS"])
        lib = Path(native["LLAMA_CPP_LIB_PATH"])
    tree = bindings / "vendor/llama.cpp"
    header = tree / "ggml/src/ggml-cuda/rotation.cuh"
    print(f"Copy {HERE / 'rotation.cuh'} to {header}", flush=True)
    if not dry_run:
        shutil.copyfile(HERE / "rotation.cuh", header)
    for patch in (HERE / "rotation.patch", GEMM / "pk6-lt.patch"):
        run("patch", "--batch", "--forward", "--fuzz=0", "-d", tree, "-p1", "-i", patch)
    run("cmake", "--build", tree / "build", "--target", "llama", "-j", jobs)

    settings = {
        "IRONMULE_GGML_BINDINGS": str(bindings),
        "LLAMA_CPP_LIB_PATH": str(lib),
        **SETTINGS,
        **PROFILES[profile],
    }
    if profile != "rotate":
        # These profiles qualify without an external cuBLASLt plan.
        settings.update(IRONMULE_EARLY_PREFILL="1", IRONMULE_LT_LIB="", IRONMULE_LT_PLAN="")
    else:
        plugin = out / "liblt.so"
        run(compiler, "-arch=sm_80", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-shared",
            GEMM / "tune.cu", "-o", plugin, "-lcublas", "-lcublasLt")
        settings.update(IRONMULE_LT_LIB=str(plugin), IRONMULE_LT_PLAN=str(out / "lt.plan"))
    print(f"Profile {profile}, rotation {settings['IRONMULE_ROTATE']}, early prefill {settings['IRONMULE_EARLY_PREFILL']}")
    prefix = f"{lib}:{compiler.parent.parent / 'lib64'}"
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        settings["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    search = os.environ.get("LD_LIBRARY_PATH")
    print(f"Calibrate IRONMULE_LT_ROWS={shlex.quote(ROWS)}", flush=True)
    run(sys.executable, "-c", "from lab.pk1.rotate.prepare import calibrate; calibrate()",
        env={**os.environ, **settings, "LD_LIBRARY_PATH": prefix + (":" + search if search else ""),
             "IRONMULE_LT_ROWS": ROWS})

    target = out / "env.sh"
    if dry_run:
        print(f"Would write {target} with native paths and the following trial settings")
        for key, value in settings.items():
            if key in SETTINGS or key == "IRONMULE_GGML_PREFIX_REUSE":
                print(f"  {key}={value}")
        return
    lines = [f"export {name}={shlex.quote(value)}\n" for name, value in settings.items()]
    lines.append(f'export LD_LIBRARY_PATH={shlex.quote(prefix)}${{LD_LIBRARY_PATH:+:${{LD_LIBRARY_PATH}}}}\n')
    temp = out / "env.tmp"
    temp.write_text("".join(lines))
    temp.chmod(0o600)
    temp.replace(target)
    print("Prepared local trial. Keep the plan private and qualify the model before benchmarking.")
    print("source " + shlex.quote(str(target)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Source OUTPUT/env.sh after success. This command does not rent hardware or run model benchmarks.",
    )
    parser.add_argument("--output", "--out", type=Path, required=True, help="new private directory to create")
    parser.add_argument("--jobs", "-j", type=int, default=8, help="parallel build jobs (default 8)")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="rotate",
                        help="rotate up and gate (default), add down and query with Q8 KV (wide), "
                             "cache all FFN weights with 1,280 tokens per stream (chat, balanced, swift), "
                             "or reproduce a failed quality check (bounded, short)")
    parser.add_argument("--dry-run", action="store_true", help="show the steps without CUDA or any writes")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        prepare(args.output.expanduser().absolute(), args.jobs, args.dry_run, args.profile)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Preparation failed. {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
