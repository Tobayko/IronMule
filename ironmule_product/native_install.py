"""Offline, opt-in Linux builds of the three Rust learning libraries."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile

from .errors import InvalidRequest, NativeInstallError
from .local_build import RECEIPT, inventory, read_receipt, run_tool, staging

ENV = "IRONMULE_NATIVE_DIR"
ROOT = Path(__file__).resolve().parents[1]
CRATES = ("experiment_planner", "online_controller", "serving_learner")
LIBS = {name: f"libironmule_{name}.so" for name in CRATES}


def _inputs(copy: Path | None = None) -> str:
    """Bind the install to the shipped Rust inputs, Python callers and IronMule version."""
    source = ROOT / "ironmule_native"
    if not source.is_dir() and (ROOT / "pyproject.toml").is_file():
        source = ROOT / "native"
    hashes = {}
    for name in ("ironmule/_version.py", "ironmule_controller.py", "ironmule/dream.py",
                 "ironmule_product/live_learning.py"):
        hashes[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for name in (*CRATES, "optimizer"):
        crate = source / name
        modules = set((crate / "src").glob("*.rs")) | {crate / "src/lib.rs"}
        for path in (crate / "Cargo.toml", crate / "Cargo.lock", *sorted(modules)):
            relative = path.relative_to(source)
            data = path.read_bytes()
            hashes[relative.as_posix()] = hashlib.sha256(data).hexdigest()
            if copy is not None:
                dest = copy / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _receipt(bundle: Path, inputs: str) -> dict:
    files = inventory(bundle)
    if set(files) != set(LIBS.values()):
        raise InvalidRequest("incomplete or unexpected native libraries")
    return {"schema": "ironmule.native-install.v1", "system": sys.platform, "machine": platform.machine(),
            "inputs_sha256": inputs, "files": files}


def verify(directory: Path) -> None:
    try:
        if read_receipt(directory) != _receipt(directory / "runtime", _inputs()):
            raise InvalidRequest("the learning libraries do not match this installation")
    except (OSError, InvalidRequest, ValueError, RecursionError) as exc:
        raise NativeInstallError(f"Cannot verify {ENV}. Rebuild in a new directory or unset {ENV}") from exc


def library(component: str) -> Path:
    """An explicit selection must never silently load a different or stale library."""
    root = Path(os.environ[ENV]).absolute()
    verify(root)
    return root / "runtime" / LIBS[component]


def _exercise() -> None:
    """Exercise all three production bindings against throwaway state in a child."""
    from ironmule import dream
    from ironmule_controller import OnlineController
    from .live_learning import LiveLearning

    with closing(dream.Planner(dream.DEFAULT_CONFIG, arms=["probe"])) as planner:
        planner.observe("probe", 0.01, 1.0)
        planner.fail("probe", 1.0)
        saved = planner.checkpoint()
    with closing(dream.Planner(dream.DEFAULT_CONFIG, saved, arms=["probe"])) as restored:
        record = restored.status("probe")
        if record["observations"] != 1 or record["failures"] != 1:
            raise RuntimeError("planner restore failed")
    binding = {"purpose": "installation check", "worker_sources_sha256": _inputs()}
    with OnlineController(binding, start_worker=False) as controller:
        if controller.snapshot()["last_error"]:
            raise RuntimeError("online controller did not initialize")
    with closing(LiveLearning(Path.cwd() / "scratch", binding, capacity=4, reference_width=4,
                              reference_gather_ms=0, join=False, max_pending=4, request_timeout_s=30)) as learner:
        if not learner.eligible or learner.status()["strategy"]["active"] != "reference":
            raise RuntimeError("serving learner did not initialize on the reference")


def _probe(directory: Path) -> None:
    # No caller credentials, working directory, models, real traffic or persistent learner state.
    command = [sys.executable, "-I", "-B", "-c",
               "import sys; sys.path.insert(0, sys.argv[1]); "
               "from ironmule_product.native_install import _exercise; _exercise()", str(ROOT)]
    with tempfile.TemporaryDirectory() as home:
        env = {"HOME": home, "TMPDIR": home, "PATH": os.defpath, ENV: str(directory.absolute()),
               "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
        result = subprocess.run(command, cwd=home, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, timeout=60)
    if result.returncode:
        raise InvalidRequest("the native learning self-check failed")


def check_install(directory: Path) -> None:
    """Exercise all of the selected libraries, without changing the caller's selection."""
    if sys.platform != "linux":
        raise InvalidRequest("these learning libraries require Linux")
    verify(directory)
    _probe(directory)


def build(output: Path) -> None:
    if not shutil.which("cargo"):
        raise InvalidRequest("install Rust and Cargo 1.80 or newer first")
    with staging(output) as (work, bundle):
        source = work / "sources"
        inputs = _inputs(source)
        target = work / "target"
        env = {"CARGO_HOME": str(work / "cargo"), "CARGO_NET_OFFLINE": "true", "RUSTUP_AUTO_INSTALL": "0",
               "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup"))}
        for name in CRATES:
            run_tool(["cargo", "build", "--release", "--lib", "--locked", "--offline",
                      "--jobs", "2", "--target-dir", str(target), "--manifest-path",
                      str(source / name / "Cargo.toml")], work, env)
            shutil.copyfile(target / "release" / LIBS[name], bundle / LIBS[name])
        receipt = _receipt(bundle, inputs)
        (bundle / RECEIPT).write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        _probe(work)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="ironmule native",
                                     description="Build or check the Rust learning libraries on Linux.")
    commands = parser.add_subparsers(dest="action", required=True)
    install = commands.add_parser("build", help="build offline with Cargo and Rust 1.80 or newer")
    install.add_argument("--output", type=Path, required=True, help="new, private library directory")
    check = commands.add_parser("check", help="verify the files and exercise all three bindings")
    check.add_argument("directory", nargs="?", type=Path, default=os.environ.get(ENV),
                       help=f"directory created by build (default: {ENV})")
    args = parser.parse_args(argv)
    try:
        if sys.platform != "linux":
            raise InvalidRequest("this native build command requires Linux")
        if args.action == "build":
            build(args.output)
            directory = args.output
        else:
            if args.directory is None:
                parser.error(f"provide a build directory or set {ENV}")
            directory = args.directory
            check_install(directory)
    except (OSError, InvalidRequest, subprocess.SubprocessError) as exc:
        print(f"ironmule native: {exc}", file=sys.stderr)
        return 1
    print("Verified the experiment planner, online controller and serving learner with temporary state.")
    print("To select these libraries for this shell, run")
    print(f"  export {ENV}={shlex.quote(str(directory.resolve()))}")
    return 0
