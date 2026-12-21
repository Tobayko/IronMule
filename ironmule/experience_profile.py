"""Portable hardware observations for prioritizing local experiments.

Discovery belongs outside the request path. A matching description, even
from this host, never authorizes a kernel or changes the serving plan.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

from ironmule_devices import ggml_devices
from ironmule_product.hardware_profile import bandwidth_gb_s

from . import ggml_engine, hw, kernel_gen, pilot
from ._version import __version__

KIND = "hardware"
_ISA = frozenset(["sse", "sse2", "ssse3", "sse4_1", "sse4_2", "f16c", "fma", "avx", "avx2", "avx_vnni", "avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512_vnni", "avx512_bf16", "avx512_fp16", "amx_tile", "amx_bf16", "amx_int8", "neon", "asimd", "asimddp", "asimdhp", "dotprod", "fp16", "bf16", "i8mm", "sve", "sve2", "svei8mm", "svebf16", "sme", "sme2", "rvv", "zfh", "zvfh", "altivec", "vsx"])
_FIELDS = {"schema", "system", "arch", "cpu", "isa", "cpu_logical", "usable_cores", "ram_bytes",
           "usable_ram_bytes", "gpus", "compiler", "nvcc", "python", "ironmule"}
_GPU = {"provider", "name", "cc", "memory_bytes", "peak_bandwidth_gb_s", "driver", "driver_version", "runtime"}


def _label(value):
    # Keep model names, never identifiers, paths or raw command output.
    if (type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._()+,\[\]-]{0,127}", value)
            and not re.search(r"[a-fA-F0-9]{8}-(?:[a-fA-F0-9]{4}-){3}[a-fA-F0-9]{12}", value)):
        return value
    return None


def _positive(n):
    return n if type(n) is int and 0 < n < 2**63 else None


def _cpu():
    try:
        lines = Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
    except OSError:
        return _label(hw._sysctl("machdep.cpu.brand_string")), []
    name, common = None, None
    for line in lines:
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key in ("model name", "cpu model") and name is None:
            name = _label(value.split(" @ ")[0])
        if key in ("flags", "features", "isa"):
            flags = set(re.split(r"[ _]" if key == "isa" else r"\s+", value.lower()))
            if key == "isa" and re.match(r"rv(?:32|64)[a-z]*v", value):
                flags.add("rvv")
            common = (_ISA if common is None else common) & flags
    return name, sorted(common or ())


def _output(*command):
    try:
        return subprocess.check_output(command, stderr=subprocess.DEVNULL, timeout=3, text=True)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def _compilers():
    cxx = _output("c++", "--version").split("\n", 1)[0].lower()
    family = "clang" if "clang" in cxx else "gcc" if re.match(r"(?:c\+\+|gcc|g\+\+) ", cxx) else None
    version = re.search(r"\b\d+(?:\.\d+){1,3}\b", cxx)
    compiler = f"{family} {version[0]}" if family and version else None
    # An installed toolkit can be observed without a GPU or compiling code.
    nvcc = kernel_gen.cuda_compiler_for(())
    release = re.search(r"\bV(\d+\.\d+\.\d+)\b", _output(nvcc, "--version")) if nvcc else None
    return compiler, release[1] if release else None


def _nvidia():
    """Use UUIDs only in memory to match SMI rows to the driver's visible order."""
    visible = kernel_gen._visible_cuda_devices()
    if not visible:
        return {}
    details = {}
    raw = _output("nvidia-smi", "--query-gpu=uuid,memory.total,driver_version", "--format=csv,noheader,nounits")
    for line in raw.splitlines():
        parts = [v.strip() for v in line.split(",")]
        if len(parts) == 3 and parts[0].startswith("GPU-"):
            uuid, mib, driver = parts
            details[uuid[4:].replace("-", "").lower()] = (
                int(mib) << 20 if re.fullmatch(r"\d{1,9}", mib) else None,
                driver if re.fullmatch(r"\d+(?:\.\d+){1,3}", driver) else None)
    return {f"CUDA{i}": (card, *details.get(card["uuid"], (None, None))) for i, card in enumerate(visible)}


def _gpus():
    cards = _nvidia()
    cards_by_uuid = {item[0]["uuid"]: item for item in cards.values()}
    devices = list(ggml_devices())
    if not any(d.get("provider") == "cuda" for d in devices):
        devices.extend({"provider": "cuda", "name": label} for label in cards)
    result = []
    for device in devices:
        provider = _label(device.get("provider"))
        if not provider:
            continue
        observed = None
        if provider == "cuda":
            uuid = device.get("uuid")
            observed = cards_by_uuid.get(uuid) if uuid else cards.get(device.get("name"))
        card, memory, version = observed or ({}, None, None)
        name = _label(device.get("description")) or _label(card.get("name"))
        result.append({"provider": provider, "name": name, "cc": _label(card.get("cc")),
                       "memory_bytes": _positive(device.get("total_memory")) or memory,
                       "peak_bandwidth_gb_s": bandwidth_gb_s(name), "driver_version": version,
                       "driver": _positive(device.get("driver")), "runtime": _positive(device.get("runtime"))})
    return result


def discover() -> dict:
    """Read capabilities and process limits, without running a benchmark."""
    cpu, isa = _cpu()
    compiler, nvcc = _compilers()
    ram = _positive(hw.installed_memory_bytes())
    try:
        usable = _positive(ggml_engine.memory_bytes()[1])
    except (AttributeError, OSError, ValueError):
        usable = None
    return {"schema": 1, "system": platform.system(), "arch": platform.machine(),
            "cpu": cpu, "isa": isa, "cpu_logical": _positive(os.cpu_count()), "usable_cores": pilot.usable_cores(),
            "ram_bytes": ram, "usable_ram_bytes": usable, "gpus": _gpus(), "compiler": compiler, "nvcc": nvcc,
            "python": platform.python_version(), "ironmule": __version__}


def _valid(p):
    if (type(p) is not dict or set(p) != _FIELDS or type(p["schema"]) is not int or p["schema"] != 1
            or not all(_label(p[k]) for k in ("system", "arch", "python", "ironmule"))
            or any(p[k] is not None and not _label(p[k]) for k in ("compiler", "nvcc", "cpu"))
            or any(p[k] is not None and not _positive(p[k])
                   for k in ("cpu_logical", "usable_cores", "ram_bytes", "usable_ram_bytes"))
            or type(p["isa"]) is not list or any(type(v) is not str or v not in _ISA for v in p["isa"])
            or p["isa"] != sorted(set(p["isa"])) or type(p["gpus"]) is not list):
        return False
    for d in p["gpus"]:
        if (type(d) is not dict or set(d) != _GPU or not _label(d["provider"])
                or any(d[k] is not None and not _label(d[k]) for k in ("name", "driver_version", "cc"))
                or any(d[k] is not None and not _positive(d[k]) for k in ("driver", "runtime", "memory_bytes"))
                or d["peak_bandwidth_gb_s"] != bandwidth_gb_s(d["name"])):
            return False
    return True


def _scope(profile):
    if not _valid(profile):
        raise ValueError("invalid portable hardware profile")
    return {"arch": profile["arch"], "providers": sorted({d["provider"] for d in profile["gpus"]})}


def observe(memory, profile) -> str:
    """Persist only the public inventory fields."""
    return memory.append(KIND, _scope(profile), profile)


def _ratio(a, b):
    return min(a, b) / max(a, b) if a and b else float(a == b)


def _score(a, b):
    # Relative capacities and common instructions make the ordering independent
    # of byte units. Compare multiple GPUs in their visible order.
    x, y = set(a["isa"]), set(b["isa"])
    host = [len(x & y) / len(x | y) if x or y else 1, a["cpu"] == b["cpu"]]
    host.extend(_ratio(a[k], b[k]) for k in ("usable_cores", "usable_ram_bytes", "cpu_logical", "ram_bytes"))
    software = ("system", "compiler", "nvcc", "python", "ironmule")
    host.append(sum(a[k] == b[k] for k in software) / len(software))
    score = sum(host) / len(host)
    count = max(len(a["gpus"]), len(b["gpus"]))
    if count:
        def match(u, v):
            if u["provider"] != v["provider"]:
                return 0
            parts = [u[k] == v[k] for k in ("name", "cc", "driver", "runtime", "driver_version")]
            parts.extend(_ratio(u[k], v[k]) for k in ("memory_bytes", "peak_bandwidth_gb_s"))
            return sum(parts) / len(parts)

        devices = sum(match(u, v) for u, v in zip(a["gpus"], b["gpus"]))
        score = (score + devices / count) / 2
    return score


def nearest(memory, profile) -> list[dict]:
    """Rank same-architecture, same-provider observations for experiment advice only."""
    scope = _scope(profile)
    matches = []
    for record in memory.entries(kind=KIND, scope=scope):
        other = record["payload"]
        if not _valid(other) or _scope(other) != scope:
            continue
        matches.append({"id": record["id"], "profile": other, "imported": record["imported"],
                        "exact": other == profile, "score": _score(profile, other), "advice_only": True})
    return sorted(matches, key=lambda row: (not row["exact"], -row["score"], row["imported"], row["id"]))
