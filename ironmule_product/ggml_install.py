"""Build the pinned, unpatched Linux GGML runtime for an explicit local directory.

This is a user-invoked install, never a request handler or a Dream action.
The source pin authenticates the input. The local inventory detects damage,
not an attacker able to replace the entire install and its inventory.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from contextlib import contextmanager

from .errors import InvalidRequest
from .local_build import RECEIPT, inventory, read_receipt, run_tool, staging

VERSION = "0.3.38"
SOURCE = f"llama_cpp_python-{VERSION}"
URL = ("https://files.pythonhosted.org/packages/6c/50/"
       f"e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/{SOURCE}.tar.gz")
SIZE = 79_441_646
SHA256 = "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f"


def _source(work: Path, archive: Path | None) -> Path:
    """Check a private copy before reading any archive member or running CMake."""
    if archive is not None and not stat.S_ISREG(archive.lstat().st_mode):
        raise InvalidRequest("the source archive must be a regular file")
    digest = hashlib.sha256()
    remaining = SIZE
    local = work / "source.tar.gz"
    with (urllib.request.urlopen(URL, timeout=60) if archive is None else archive.open("rb")) as source:
        with local.open("xb") as target:
            while block := source.read(min(remaining + 1, 1 << 20)):
                remaining -= len(block)
                if remaining < 0:
                    break
                digest.update(block)
                target.write(block)
    if remaining or digest.hexdigest() != SHA256:
        raise InvalidRequest(f"wrong size or SHA-256 for {SOURCE}.tar.gz")
    with tarfile.open(local, "r:gz") as bundle:
        for entry in bundle:
            path = Path(entry.name)
            if not entry.isfile() or path.parts[:1] != (SOURCE,) or ".." in path.parts:
                raise InvalidRequest("unexpected source archive entry")
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(entry) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return work / SOURCE


def _compile(source: Path, build: Path, jobs: int, cuda: str | None) -> None:
    options = [
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        # Ship just the libraries. Resolve sibling GGML objects before any
        # other install, with no build paths or empty (cwd) search entry.
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN",
        "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags",
        "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_CCACHE=OFF",
        f"-DGGML_CUDA={'ON' if cuda else 'OFF'}",
    ]
    if cuda:
        options.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda}")
    commands = [
        ["cmake", "-S", str(source / "vendor/llama.cpp"), "-B", str(build), *options],
        ["cmake", "--build", str(build), "--target", "llama", "--parallel", str(jobs)],
    ]
    # The source release needs no account, tokens, model state or Git configuration.
    env = {k: os.environ[k] for k in ("CC", "CXX", "CUDACXX", "CUDA_HOME", "LD_LIBRARY_PATH")
           if k in os.environ}
    for command in commands:
        run_tool(command, build.parent, env)


def _assemble(source: Path, build: Path, bundle: Path) -> None:
    package = bundle / "python/llama_cpp"
    package.mkdir(parents=True)
    for path in (source / "llama_cpp").glob("*.py"):
        shutil.copyfile(path, package / path.name)
    shutil.copyfile(source / "LICENSE.md", bundle / "LICENSE-bindings.md")
    shutil.copyfile(source / "vendor/llama.cpp/LICENSE", bundle / "LICENSE-llama.cpp")
    lib = bundle / "lib"
    lib.mkdir()
    for path in (build / "bin").glob("lib*.so*"):
        if path.is_symlink():
            (lib / path.name).symlink_to(path.resolve(strict=True).name)
        else:
            shutil.copyfile(path, lib / path.name)


def _receipt(bundle: Path, cuda: str | None) -> dict:
    if cuda is not None and (not isinstance(cuda, str) or not re.fullmatch(r"[1-9][0-9]{1,2}", cuda)):
        raise InvalidRequest("use one numeric CUDA architecture such as 86")
    files = inventory(bundle)
    if not {"lib/libllama.so", "lib/libggml.so", "lib/libggml-cpu.so",
            "python/llama_cpp/__init__.py", "python/llama_cpp/llama_cpp.py"} <= files.keys():
        raise InvalidRequest("incomplete GGML runtime")
    if ("lib/libggml-cuda.so" in files) != (cuda is not None):
        raise InvalidRequest("GGML backend does not match the requested device")
    return {"schema": "ironmule.ggml-install.v1", "source": SOURCE, "sha256": SHA256,
            "cuda": cuda, "files": files}


def cpu_chat(directory: Path) -> bool:
    """Select chat defaults without loading libraries or granting any execution permission."""
    try:
        entry = read_receipt(directory)
        return entry["cuda"] is None or os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0"
    except (OSError, KeyError, ValueError, RecursionError) as exc:
        raise InvalidRequest("cannot read GGML directory. Run ironmule ggml check DIR.") from exc


def verify(directory: Path) -> dict:
    try:
        entry = read_receipt(directory)
        if entry != _receipt(directory / "runtime", entry.get("cuda")):
            raise InvalidRequest("GGML files changed. Build again in a new directory.")
        return entry
    except (OSError, ValueError, RecursionError) as exc:
        raise InvalidRequest("cannot verify GGML directory. Run ironmule ggml check DIR.") from exc


def _paths(bundle: Path) -> dict[str, str]:
    return {"IRONMULE_GGML_BINDINGS": str(bundle / "python"), "LLAMA_CPP_LIB_PATH": str(bundle / "lib"),
            "PYTHONDONTWRITEBYTECODE": "1"}


def check_install(directory: Path, expected: str | None = None) -> str:
    """Run the same device check for a server launch, doctor and ggml check."""
    if sys.platform != "linux":
        raise InvalidRequest("this backend requires Linux")
    cuda = verify(directory)["cuda"]
    provider = "cuda" if cuda else "cpu"
    if expected is not None and provider != expected:
        raise InvalidRequest(f"the selected GGML build targets {provider}, requested {expected}")
    _probe(directory.resolve() / "runtime", cuda)
    return provider


@contextmanager
def selected(directory: Path):
    """Select one explicit backend for the server and its worker children."""
    if "llama_cpp" in sys.modules:
        raise InvalidRequest("start a new process to select a GGML backend")
    # Check that the loader uses this complete set of libraries, even if the
    # caller has other versions installed. Serving still runs its own gate.
    check_install(directory)
    paths = _paths(directory.resolve() / "runtime")
    previous = {key: os.environ.get(key) for key in paths}
    added = paths["IRONMULE_GGML_BINDINGS"] not in sys.path
    no_bytecode = sys.dont_write_bytecode
    try:
        os.environ.update(paths)
        sys.dont_write_bytecode = True
        yield
    finally:
        sys.dont_write_bytecode = no_bytecode
        if added and paths["IRONMULE_GGML_BINDINGS"] in sys.path:
            sys.path.remove(paths["IRONMULE_GGML_BINDINGS"])
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


_PROBE = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from ironmule_devices import bindings, verify_ggml
module = bindings()
lib = Path(os.environ["LLAMA_CPP_LIB_PATH"])
if (module.__version__ != sys.argv[2] or Path(module.llama_cpp._lib._name).parent != lib
        or Path(module.__file__).parent.parent != Path(os.environ["IRONMULE_GGML_BINDINGS"])):
    sys.exit("unexpected GGML backend")
if not verify_ggml(sys.argv[3]):
    sys.exit("missing GGML device")
for line in Path("/proc/self/maps").read_text().splitlines():
    parts = line.split(maxsplit=5)
    if len(parts) == 6:
        image = Path(parts[-1])
        if image.name.startswith(("libggml", "libllama.so")) and image.parent != lib:
            sys.exit("mixed GGML libraries")
"""


def _probe(bundle: Path, cuda: str | None) -> None:
    provider = "cuda" if cuda else "cpu"
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
           if k in os.environ}
    command = [sys.executable, "-I", "-B", "-c", _PROBE, str(Path(__file__).resolve().parents[1]), VERSION, provider]
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, TMPDIR=home, **_paths(bundle))
        try:
            result = subprocess.run(command, cwd=home, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise InvalidRequest(f"GGML {provider} device check timed out") from exc
    if result.returncode:
        raise InvalidRequest(f"GGML {provider} failed its isolated device check")


def build(output: Path, archive: Path | None, jobs: int, cuda: str | None) -> None:
    if not shutil.which("cmake"):
        raise InvalidRequest("install CMake, Make and a C++ compiler first")
    with staging(output) as (work, bundle):
        print(f"Checking {SOURCE} source against the published SHA-256...", flush=True)
        source = _source(work, archive)
        _compile(source, work / "build", jobs, cuda)
        _assemble(source, work / "build", bundle)
        entry = _receipt(bundle, cuda)
        _probe(bundle, cuda)
        (bundle / RECEIPT).write_text(json.dumps(entry, sort_keys=True), encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="ironmule ggml", description="Build or check a local Linux GGUF backend.")
    commands = parser.add_subparsers(dest="action", required=True)
    install = commands.add_parser("build", allow_abbrev=False,
                                  help="build the pinned stock llama.cpp backend in a new directory")
    choice = install.add_mutually_exclusive_group(required=True)
    choice.add_argument("--archive", type=Path, help=f"use a local {SOURCE}.tar.gz")
    choice.add_argument("--download", action="store_true", help=f"download {SOURCE} source from PyPI (79 MB)")
    install.add_argument("--output", type=Path, required=True, help="new, private backend directory")
    install.add_argument("--jobs", type=int, default=2, help="parallel compiler jobs (default 2)")
    install.add_argument("--cuda", help="also build and verify CUDA on this device, e.g. 86 for RTX A6000")
    check = commands.add_parser("check", help="check the files and run a small device computation")
    check.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if sys.platform != "linux":
            raise InvalidRequest("this backend builder requires Linux")
        if args.action == "build":
            if args.jobs < 1:
                parser.error("--jobs must be positive")
            if args.cuda is not None and not re.fullmatch(r"[1-9][0-9]{1,2}", args.cuda):
                parser.error("--cuda takes a single architecture number such as 86")
            build(args.output, args.archive, args.jobs, args.cuda)
            directory, provider = args.output, "cuda" if args.cuda else "cpu"
        else:
            directory = args.directory
            provider = check_install(directory)
    except (InvalidRequest, OSError, subprocess.SubprocessError, tarfile.TarError, http.client.HTTPException) as exc:
        print(f"ironmule ggml: {exc}", file=sys.stderr)
        return 1
    print(f"GGML {provider.upper()} verified with a small F32 addition.")
    print("Start a local chat with:")
    print(f"  ironmule start --gguf MODEL.gguf --ggml-dir {shlex.quote(str(directory))}")
    return 0
