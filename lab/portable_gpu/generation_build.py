"""Freeze native libraries from the reusable build before launching an experiment."""
from __future__ import annotations

import fcntl
import hashlib
import hmac
import mmap
import os
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ironmule import arrival_policy, moe_codegen, wave_policy
from ironmule._experience_store import encode, key_bytes, locked, sha

from . import trial_worker
from .paired_watch import NATIVE

CACHE_VERSION = "native-cmake-v1"
_CACHE_TAG = ".ironmule-native-cache"
_LIB = r"lib[A-Za-z0-9_+-]+\.so"
_VERSIONED = re.compile(rf"({_LIB})(?:\.[0-9]+)*")


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _cache_info(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
        raise ValueError("unsafe native build file")
    return info


def _cache_file(path):
    _cache_info(path)
    return _digest(path)


def _identity(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("expected native build directory")
    return [str(path.resolve(strict=True)), info.st_dev, info.st_ino]


@contextmanager
def native_cache(args, memory, base):
    """Reuse only a locally sealed CMake/Ninja build for these native CPU and GPU targets."""
    runtime = base.get("runtime", {})
    if "build_cache" not in runtime:
        # Legacy scopes have no build receipt. Only binding() creates new live scopes.
        yield None
        return
    if runtime["build_cache"] != CACHE_VERSION:
        raise ValueError("unknown native build protocol")
    tree, build = args.bindings / "vendor/llama.cpp", args.build
    with locked(memory.root):
        key = key_bytes(memory.root)
    build.mkdir(parents=True, mode=0o700, exist_ok=True)
    _private(build)
    fd = os.open(build, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = _identity(build)
        source = _identity(tree)
        # A virtual host can mask CPU instructions without changing the model name.
        features = sorted({line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                           if line.partition(":")[0].strip().lower() in {"flags", "features"}})
        cmake = _cache_file(tree / "CMakeLists.txt")
        inputs = [CACHE_VERSION, base["hardware"], features, runtime["bindings_sha256"], target, source, cmake]
        fresh = not os.listdir(fd)
        marker = build / _CACHE_TAG
        if not fresh and not os.path.lexists(marker):
            raise ValueError("unbound native cache, choose an empty private --build")

        def check():
            nonlocal fresh
            if (not os.path.samestat(build.lstat(), os.fstat(fd)) or _identity(tree) != source
                    or _cache_file(tree / "CMakeLists.txt") != cmake):
                raise ValueError("native build or source changed")
            _identity(build / "CMakeFiles")
            if os.path.lexists(build / "bin"):
                _identity(build / "bin")
            digests = [_cache_file(build / name) for name in ("CMakeCache.txt", "build.ninja", "CMakeFiles/rules.ninja")]
            lines = (build / "CMakeCache.txt").read_bytes().splitlines()
            for field, location in (("CMAKE_HOME_DIRECTORY", source[0]), ("CMAKE_CACHEFILE_DIR", target[0])):
                prefix = field.encode() + b":"
                if [line for line in lines if line.startswith(prefix)] != [prefix + b"INTERNAL=" + os.fsencode(location)]:
                    raise ValueError("CMake cache belongs to another source or build")
            tag = hmac.digest(key, encode([inputs, digests]), "sha256")
            if fresh:
                # The directory was empty under our lock. No pre-existing cache can be adopted.
                out = os.open(_CACHE_TAG, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
                with os.fdopen(out, "wb") as stream:
                    stream.write(tag)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(fd)
                fresh = False
            if _cache_info(marker).st_size != len(tag) or not hmac.compare_digest(marker.read_bytes(), tag):
                raise ValueError("native cache does not match local hardware or build, choose an empty --build")

        if not fresh:
            check()
        yield check
    finally:
        os.close(fd)


def _validate_binary(binary):
    if (type(binary) is not dict or "libllama.so" not in binary
            or any(not re.fullmatch(_LIB, name) or not re.fullmatch("[a-f0-9]{64}", digest)
                   for name, digest in binary.items())):
        raise ValueError("invalid native binary identity")


def _dynamic_sections(directory, names, *, symbols=False):
    """One bounded readelf process per frozen inventory. Never reuse a previous result."""
    if not names or any(not re.fullmatch(_LIB, name) for name in names) or len(set(names)) != len(names):
        raise ValueError("invalid native ELF inventory")
    flags = ["--dyn-syms", "--wide"] if symbols else []
    listing = subprocess.check_output(["readelf", "-d", *flags, "--", *names], cwd=directory, text=True, timeout=15,
                                      env={"PATH": os.defpath, "LC_ALL": "C"})
    parts = re.split(r"(?m)^File: ([^\n]*)\n", listing)
    # GNU readelf omits the header for a single file. Never assign a
    # multiple-file output to libraries solely by their relative positions.
    if len(names) == 1 and len(parts) == 1:
        return [listing]
    if parts[0].strip() or parts[1::2] != list(names):
        raise ValueError("ambiguous native ELF sections")
    return parts[2::2]


def _dynamic(output):
    fields = re.findall(r"(?m)^[ \t]*0x[0-9a-fA-F]+[ \t]+\((NEEDED|SONAME|RPATH)\)"
                        r"[^\n\[]*\[([^\[\]\n]+)\][ \t]*$", output)
    if len(fields) != len(re.findall(r"\((?:NEEDED|SONAME|RPATH)\)", output)):
        raise ValueError("incomplete native ELF fields")
    if any(field == "RPATH" or "/" in name for field, name in fields):
        raise ValueError("unsafe ELF search path or dependency")
    sonames = [name for field, name in fields if field == "SONAME"]
    if len(sonames) != 1:
        raise ValueError("expected one ELF SONAME")
    return sonames[0], [name for field, name in fields if field == "NEEDED"]


def strategy_exports(build, plan, layout, *, width8=False, scalar=None):
    """Reject stale Ninja output before loading a model. Live dispatch is checked separately."""
    library = _source_library(Path(build) / "bin", "libggml-cuda.so")
    listing = subprocess.check_output(["readelf", "--dyn-syms", "--wide", "--", str(library)],
                                      text=True, timeout=15, env={"PATH": os.defpath, "LC_ALL": "C"})
    return _check_exports(library, listing, plan, layout, width8=width8, scalar=scalar)


def _check_exports(library, listing, plan, layout, *, width8=False, scalar=None):
    names = {"ironmule_layout_calls", "ironmule_layout_sha256", "ironmule_strategy_json", "ironmule_short_mmq_calls"}
    columns = {"ironmule_width_stripe", "ironmule_striped_calls", "ironmule_mmvq_policy"}
    names.update(columns)
    # The isolated arithmetic oracle checks the common exports. The builder
    # and frozen HTTP worker separately require the selected telemetry ABI.
    if scalar is not None or not moe_codegen.scalar_plan(plan):
        names.add("ironmule_scalar_mmvq_calls")
    names.add("ironmule_width8_calls")
    expected = set()
    if scalar is not None and type(scalar) is not bool:
        raise ValueError("invalid scalar MMVQ verification")
    if scalar:
        if not moe_codegen.scalar_plan(plan) or width8 or layout is not None:
            raise ValueError("unbound scalar MMVQ export")
        expected.add("ironmule_scalar_mmvq_calls")
    if width8:
        if plan is None:
            raise ValueError("width8 requires a strategy image")
        expected.add("ironmule_width8_calls")
    markers = []
    mapping = "screen" if plan == "screen" else (plan or {}).get("stripe_map")
    if mapping is not None:
        expected.update(columns)
        markers.append(b"ironmule.columns.v1=" + encode(mapping))
    if layout is not None:
        expected.update(("ironmule_layout_calls", "ironmule_layout_sha256"))
        if "short_bits" in layout:
            expected.add("ironmule_short_mmq_calls")
        markers.append(layout["sha256"].encode("ascii"))
    if isinstance(plan, dict):
        expected.add("ironmule_strategy_json")
        markers.append(encode(plan))
    found = []
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[7].split("@")[0] in names:
            if fields[3:6] != ["FUNC", "GLOBAL", "DEFAULT"] or not fields[6].isdigit():
                raise ValueError("invalid strategy export")
            found.append(fields[7])
    if sorted(found) != sorted(expected):
        raise ValueError("CUDA strategy exports differ from requested build")
    if markers:
        with library.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as contents:
            if any(contents.find(raw + b"\0") == -1 for raw in markers):
                raise ValueError("missing linked CUDA strategy marker")
    return sorted(found)


_NO_CHECK = object()


def _split_listing(section):
    """Do not treat a truncated symbol listing as a control with no strategy."""
    parts = re.split(r"(?m)^Symbol table '\.dynsym' contains ([0-9]+) entries:\n", section)
    if len(parts) != 3:
        raise ValueError("missing or ambiguous dynamic symbol table")
    dynamic, count, listing = parts
    lines = listing.rstrip("\n").splitlines()
    if (len(lines) < 2 or lines[0].split() != ["Num:", "Value", "Size", "Type", "Bind", "Vis", "Ndx", "Name"]
            or len(lines) - 1 != int(count) or any(
                not line.lstrip().startswith(f"{i}:") or len(line.split()) < 7
                for i, line in enumerate(lines[1:]))):
        raise ValueError("incomplete dynamic symbol table")
    return dynamic, listing


def _aliases(directory, binary, *, mixed_plan=_NO_CHECK):
    aliases = {}
    names = sorted(binary)
    mixed = mixed_plan is not _NO_CHECK
    if mixed and "libggml-cuda.so" not in binary:
        raise ValueError("missing mixed CUDA library")
    sections = _dynamic_sections(directory, names, symbols=mixed)
    for name, section in zip(names, sections, strict=True):
        if mixed:
            section, symbols = _split_listing(section)
            if name == "libggml-cuda.so":
                _check_exports(directory / name, symbols, mixed_plan, None, scalar=moe_codegen.scalar_plan(mixed_plan))
        soname, dependencies = _dynamic(section)
        matched = _VERSIONED.fullmatch(soname)
        if matched is None or matched[1] != name:
            raise ValueError("ELF SONAME does not match binary identity")
        for dep in [soname, *dependencies]:
            matched = _VERSIONED.fullmatch(dep)
            if matched is None:
                if dep.startswith(("libggml", "libllama")):
                    raise ValueError("invalid native ELF dependency name")
                continue
            base = matched[1]
            if base.startswith(("libggml", "libllama")) and base not in binary:
                raise ValueError("missing native ELF dependency")
            if base in binary and dep != base:
                aliases[dep] = base
    return aliases


def _private(path):
    metadata = path.lstat()
    if (not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid()
            or metadata.st_mode & 0o077):
        raise ValueError("expected private generation directory")


def _destination(state, binary):
    _validate_binary(binary)
    return Path(state).resolve() / "builds" / sha(encode(binary))


def _verified(destination, binary, *, mixed_plan=_NO_CHECK):
    directory = destination / "bin"
    for path in (destination.parent, destination, directory):
        _private(path)
    for name, digest in binary.items():
        path = directory / name
        if not stat.S_ISREG(path.lstat().st_mode) or _digest(path) != digest:
            raise ValueError(f"frozen native binary changed: {name}")
    aliases = _aliases(directory, binary, mixed_plan=mixed_plan)
    if {entry.name for entry in directory.iterdir()} != binary.keys() | aliases.keys():
        raise ValueError("unexpected frozen native library inventory")
    for alias, target in aliases.items():
        path = directory / alias
        if not path.is_symlink() or os.readlink(path) != target:
            raise ValueError(f"frozen native alias changed: {alias}")
    return directory


def _source_library(source, name):
    current = source / name
    seen = set()
    while current.is_symlink():
        if current in seen:
            raise ValueError("cyclic build library alias")
        seen.add(current)
        target = os.readlink(current)
        if _VERSIONED.fullmatch(target) is None:
            raise ValueError("build library alias escapes its bin directory")
        current = source / target
    if not stat.S_ISREG(current.lstat().st_mode):
        raise ValueError("build library is not a regular file")
    return current


def freeze(state: Path, build: Path, binary: dict) -> Path:
    """Publish a verified build directory without sharing files with Ninja."""
    destination = _destination(state, binary)
    parent = destination.parent
    parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    _private(parent)
    descriptor = os.open(parent / ".freeze.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.lexists(destination):
            _verified(destination, binary)
            return destination
        source = Path(build).resolve(strict=True) / "bin"
        if not stat.S_ISDIR(source.lstat().st_mode):
            raise ValueError("invalid build bin directory")
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=parent) as stage:
            pending = Path(stage)
            directory = pending / "bin"
            directory.mkdir(mode=0o700)
            for name, digest in binary.items():
                target = directory / name
                shutil.copyfile(_source_library(source, name), target)
                if _digest(target) != digest:
                    raise ValueError(f"source native binary differs: {name}")
                target.chmod(0o400)
            for entry in source.iterdir():
                matched = _VERSIONED.fullmatch(entry.name)
                if matched is None or entry.name in binary:
                    continue
                base = matched[1]
                if base not in binary or _digest(_source_library(source, entry.name)) != binary[base]:
                    raise ValueError(f"unexpected source native alias: {entry.name}")
            for alias, target in _aliases(directory, binary).items():
                (directory / alias).symlink_to(target)
            _verified(pending, binary)
            pending.rename(destination)
    return destination


@contextmanager
def worker(state, scope, model, root, *, candidate: bool, timeout: float):
    """Start a worker bound to the frozen build and the scope's execution mode."""
    if type(candidate) is not bool or type(scope["runtime"]["group_equal_prompts"]) is not bool:
        raise ValueError("invalid trial execution mode")
    binary = scope["binary"]
    if not set(NATIVE.values()) <= binary.keys():
        raise ValueError("incomplete CUDA library identity")
    strategy = None
    if "strategy" in scope:
        from ironmule.evolution import validate

        validate(scope["strategy"])
        if candidate:
            strategy = scope["strategy"]
    destination = _destination(state, binary)
    checks = {"mixed_plan": strategy} if "mixed_decode" in scope["runtime"] else {}
    directory = _verified(destination, binary, **checks)
    grouped = candidate and scope["runtime"]["group_equal_prompts"]
    overrides = {"LLAMA_CPP_LIB_PATH": str(directory), "LD_LIBRARY_PATH": str(directory),
                 "GGML_BACKEND_PATH": None,
                 "IRONMULE_TRIAL_GROUP_PREFILL": str(int(grouped)),
                 "IRONMULE_GGML_PREFILL_BATCH": str(int(grouped)),
                 **{key: str(strategy[flag]) if strategy is not None and flag in strategy else None
                    for flag, key in trial_worker.STRATEGY_ENV.items()}}
    if "mixed_decode" in scope["runtime"]:
        # Same independent model read for the original, G1 and its successor.
        overrides["IRONMULE_MOE_LOAD"] = "pinned-gguf-v1"
        scalar = moe_codegen.scalar_plan(strategy)
        if scalar:
            if "paired_prefix" not in scope["runtime"] or not grouped:
                raise ValueError("scalar MMVQ requires a profiled candidate")
            overrides["IRONMULE_MOE_SCALAR_ROWS"] = str(strategy["rows"])
    if strategy and strategy.get("lead") == 3:
        from . import wave_watch

        if not wave_watch.lead_enabled(scope, strategy) or not wave_watch.short_mmq_enabled(scope, strategy):
            raise ValueError("unbound shallow admission")
        overrides["IRONMULE_MOE_LEAD_PROTOCOL"] = scope["runtime"]["mixed_lead"]
    if "prefill_rendezvous" in scope["runtime"]:
        from . import wave_watch

        if wave_watch.pair_rendezvous_enabled(scope, strategy, compact=grouped):
            overrides["IRONMULE_MOE_PAIR"] = wave_watch.PAIR_RENDEZVOUS
    if wave_policy.stagger_enabled(scope, strategy) and "cohort" in (strategy or {}):
        overrides["IRONMULE_MOE_COHORT"] = str(strategy["cohort"])
    if "join" in (strategy or {}):
        overrides["IRONMULE_MOE_JOIN"] = str(strategy["join"])
    if wave_policy.load_enabled(scope, strategy) and strategy.get("bins") == 1:
        overrides["IRONMULE_MOE_BINS"] = wave_policy.BINS
    if arrival_policy.parity_dispatch(scope, strategy):
        overrides["IRONMULE_MOE_PARITY"] = arrival_policy.PARITY
    if threshold := arrival_policy.partial_threshold(scope, strategy):
        overrides["IRONMULE_MOE_PARTIAL"] = str(threshold)
    if arrival_policy.early_dispatch(scope, strategy):
        overrides["IRONMULE_MOE_EARLY"] = wave_policy.EARLY
    if arrival_policy.cold_handoff(scope, strategy):
        overrides["IRONMULE_MOE_HANDOFF"] = arrival_policy.HANDOFF
    if arrival_policy.packet_dispatch(scope, strategy):
        overrides["IRONMULE_MOE_PACKET"] = wave_policy.PACKET
    if arrival_policy.late_pair_dispatch(scope, strategy):
        overrides["IRONMULE_MOE_LATE_PAIR"] = wave_policy.LATE_PAIR
    if wave_policy.odd_enabled(scope, strategy):
        overrides["IRONMULE_MOE_ODD"] = "1"
    if arrival_policy.dual_dispatch(scope, strategy):
        overrides["IRONMULE_MOE_DUAL"] = arrival_policy.DUAL
    if arrival_policy.native_first(scope, strategy):
        overrides["IRONMULE_MOE_DISPATCH"] = arrival_policy.NATIVE_FIRST
    if arrival_policy.enabled(scope):
        overrides["IRONMULE_MOE_ARRIVALS"] = scope["runtime"]["arrival_policy"]
    if "fifo_wake" in scope["runtime"]:
        from . import profile_watch

        if profile_watch.assigned(scope) and strategy:
            overrides["IRONMULE_PROFILE_WAKE"] = scope["runtime"]["fifo_wake"]
    if "paired_prefix" in scope["runtime"]:
        from . import profile_watch

        if profile_watch.assigned(scope) and strategy:
            if not grouped:
                raise ValueError("prefix trial needs grouped prompts")
            if "profile_live" in scope["runtime"]:
                overrides["IRONMULE_PROFILE_LIVE"] = scope["runtime"]["profile_live"]["ticket"]
            overrides.update(IRONMULE_PROFILE_PREFIX=scope["runtime"]["paired_prefix"],
                             IRONMULE_PROFILE_SHORT=scope["runtime"]["short_wave"],
                             IRONMULE_PROFILE_PAIR=scope["runtime"]["profile_pair"]["panel"],
                             IRONMULE_PROFILE_MMQ=scope["runtime"]["profile_mmq"]["panel"])
        else:
            overrides.update(IRONMULE_PROFILE_SHORT=None, IRONMULE_PROFILE_PAIR=None, IRONMULE_PROFILE_MMQ=None)
    with trial_worker.worker(model, root, candidate=candidate, timeout=timeout, overrides=overrides) as url:
        actual = trial_worker.snapshot(url)
        if actual.get("native") != {key: binary[name] for key, name in NATIVE.items()}:
            raise ValueError("worker loaded libraries outside its frozen binary identity")
        if ("strategy" in actual) != (strategy is not None) or actual.get("strategy") != strategy:
            raise ValueError("worker strategy differs from scope")
        try:
            yield url
        finally:
            _verified(destination, binary)
