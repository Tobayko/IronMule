"""Bind a capacity-aware W4 selection from calibration through the serving worker."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ironmule import w4_memory

from .errors import InvalidRequest

MARKER = "IRONMULE_GGML_W4_PLAN"
STOCK = {
    "IRONMULE_W4": "0",
    "IRONMULE_W4_TABLE": "",
    "IRONMULE_GGML_PACK": "0",
    "IRONMULE_GGML_UBATCH": "0",
    "IRONMULE_CUDA_GRAPHS_ROWS": "1",
}
TRACKED = (*STOCK, MARKER, "IRONMULE_GGML_MAX_SEQS")


def qualification_root(root):
    """Optionally reuse startup checks between two isolated, private states.

    Only allow a fixed sibling under the same owner. No serving state or
    caller-selected cache path is shared. Every cache lookup remains bound
    to its inputs and an authenticated path.
    """
    base = Path(root)
    if os.environ.get("IRONMULE_W4_SHARED_CHECKS") != "1":
        return base
    from . import state

    target = base.parent / ".w4-qualification"
    if (
        os.environ.get("IRONMULE_W4_MEMORY") != "repeatable"
        or not base.is_dir()
        or base.resolve() != base
        or base == target
        or base.parent == base
    ):
        raise InvalidRequest("shared W4 checks require isolated repeatable roots")
    for folder in (base.parent, base, target):
        state._ensure_directory(folder)
    return target


def stock():
    # Removing the library alone allows _attach_w4 to recreate a packed
    # library in an otherwise stock tuning child.
    os.environ.pop("IRONMULE_KG_LIB", None)
    os.environ.update(STOCK)


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _device():
    from ironmule import w4_kernels

    fp = w4_kernels.fingerprint()
    devices = fp.get("devices")
    if (
        not fp.get("driver")
        or not fp.get("nvcc")
        or not fp.get("cc")
        or not isinstance(devices, list)
        or len(devices) != 1
        or not isinstance(devices[0], dict)
        or not devices[0].get("uuid")
        or devices[0].get("cc") != fp["cc"]
    ):
        raise ValueError("unverified W4 calibration device")
    return _digest(fp)


def _artifact(model, lib, source, device):
    from ironmule import w4_kernels
    from ironmule.ggml_engine import file_sha256

    if (
        source.is_symlink()
        or lib.is_symlink()
        or source.parent != lib.parent
        or source.stat().st_size > 1 << 20
    ):
        raise ValueError("unbound W4 inputs")
    path = source.parent / "measurement.json"
    if path.is_symlink() or not 0 < path.stat().st_size <= 64 << 20:
        raise ValueError("invalid W4 measurement")
    saved = json.loads(path.read_bytes())
    raw = source.read_bytes()
    if (
        saved.pop("sha256") != w4_kernels._record_digest(saved)
        or saved["outcome"] != "built"
        or saved["binding"]["gguf"] != model
        or _digest(saved["binding"]["fp"]) != device
        or _digest(saved["measurement"]["fingerprint"]) != device
        or saved["measurement"]["version"] != w4_kernels.VERSION
        or saved["binding"]["mq1"] is not False
        or saved["binding"]["src"] != w4_kernels.source_digest()
        or saved["binding"]["v"] != w4_kernels.VERSION
        or saved["binding"]["tuner"] != file_sha256(w4_kernels.__file__)
        or saved["binary"] != file_sha256(str(lib))
        or saved["table"] != hashlib.sha256(raw).hexdigest()
        or w4_kernels.table_lines(saved["measurement"]).encode() != raw
    ):
        raise ValueError("changed W4 calibration")
    w4_memory.confirm_measurements(saved["measurement"], limit=w4_kernels.ERROR_BOUND)
    return raw, saved["binary"]


def _active():
    return {
        k: os.environ.get(k)
        for k in (
            *STOCK,
            "IRONMULE_GGML_PACK_TOKENS",
            "IRONMULE_MQ1",
            "IRONMULE_W4_SPLIT64",
            "IRONMULE_W4_MEMORY",
        )
    }


def _seal(spec):
    os.environ[MARKER] = _digest(spec)
    return spec


def prepare(gguf, root, *, managed, other=0, observation=None):
    """Plan native W4 for an automatic load. External tables require explicit opt-in."""
    from ironmule import ggml_engine as engine

    mode = os.environ.get("IRONMULE_W4_MEMORY")
    if (
        not os.environ.get("IRONMULE_W4_TABLE")
        or not os.environ.get("IRONMULE_KG_LIB")
        or (mode not in ("auto", "repeatable") and (mode is not None or not managed))
        or os.environ.get("IRONMULE_MQ1") == "1"
        or os.environ.get("IRONMULE_KG5") == "1"
        or os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        or os.environ.get("IRONMULE_GGML_PACK") != "1"
    ):
        if mode == "repeatable":
            raise InvalidRequest("repeatable W4 requires a bound packed calibration")
        return None
    model = engine.file_sha256(str(gguf))
    library = Path(os.environ["IRONMULE_KG_LIB"])
    source = Path(os.environ["IRONMULE_W4_TABLE"])
    device = None
    try:
        device = _device()
        table, lib_hash = _artifact(model, library, source, device)
        geometry = w4_memory.read_model(gguf)
        memory = engine.gpu_memory_bytes()
        if memory is None:
            raise ValueError("no CUDA memory reading")
        free, total = memory
        if mode == "repeatable":
            observed = free
            free = w4_memory.repeatable_capacity(observed, total)
            # Keep telemetry out of the signed execution context. Changes
            # above a fixed bound cannot select another dispatch table.
            if observation is not None:
                observation.update(
                    policy=mode,
                    observed_bucket=observed // w4_memory.GIB * w4_memory.GIB,
                    ceiling=free,
                )
        chosen = w4_memory.plan(
            geometry,
            table,
            free=free,
            total=total,
            context=engine.SEQ_CTX,
            width=engine.SEQS,
            physical=int(os.environ.get("IRONMULE_GGML_UBATCH") or 512) or 512,
            max_width=int(os.environ.get("IRONMULE_GGML_MAX_SEQS") or 64),
            extra=other,
        )
        if chosen.dispatch:
            target = (
                source
                if table == chosen.dispatch
                else w4_memory.install(Path(root) / "w4-plans", chosen)
            )
            os.environ["IRONMULE_W4_TABLE"] = str(target)
            os.environ["IRONMULE_GGML_UBATCH"] = str(chosen.physical)
        elif mode == "repeatable":
            raise ValueError("no W4 shape fits the fixed capacity")
        else:
            stock()
        record = chosen.record
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ImportError,
        OverflowError,
    ) as exc:
        if mode == "repeatable":
            raise InvalidRequest("cannot establish repeatable W4 capacity") from exc
        # A missing capacity estimate must not silently request the entire copy.
        # The baseline still has to qualify in its own child.
        stock()
        lib_hash = None
        record = {
            "schema": "ironmule.w4-memory/1",
            "mode": "stock",
            "reason": type(exc).__name__,
        }
    enabled = bool(os.environ.get("IRONMULE_KG_LIB"))
    spec = {
        "model": model,
        "device": device,
        "proposal": record,
        "library": lib_hash if enabled else None,
        "table": record["selection_sha256"] if enabled else None,
        "options": _active(),
    }
    return _seal(spec)


def after_gate(spec, gate):
    """Keep the original forecast, including when a fresh stock gate won."""
    if (
        spec is not None
        and (gate.get("kernel_fallback") or {}).get("serving") == "stock"
    ):
        if spec["options"].get("IRONMULE_W4_MEMORY") == "repeatable":
            raise InvalidRequest("repeatable W4 cannot switch to stock")
        if spec["library"] is None or any(
            os.environ.get(k) != v for k, v in STOCK.items()
        ):
            raise InvalidRequest("inconsistent stock fallback")
        spec = _seal({**spec, "library": None, "table": None, "options": _active()})
    return spec


def verify(spec, gguf):
    """A changed model, library, table or packing mode invalidates the plan."""
    if spec is None:
        if os.environ.get(MARKER):
            raise InvalidRequest("missing W4 plan")
        return
    from ironmule.ggml_engine import file_sha256

    try:
        if spec.get("device") is not None and spec["device"] != _device():
            raise ValueError("changed device")
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise InvalidRequest("W4 calibration hardware or compiler changed") from exc

    lib = os.environ.get("IRONMULE_KG_LIB")
    table = os.environ.get("IRONMULE_W4_TABLE")
    if (
        os.environ.get(MARKER) != _digest(spec)
        or spec["options"] != _active()
        or spec["model"] != file_sha256(str(gguf))
        or spec["library"] != (file_sha256(lib) if lib else None)
        or spec["table"] != (file_sha256(table) if table else None)
    ):
        raise InvalidRequest("W4 inputs changed after memory planning")


def observed(spec):
    """Read the already loaded W4 library once after warmup, off the request path."""
    if spec is None or spec["library"] is None or not hasattr(os, "RTLD_NOLOAD"):
        return None
    import ctypes

    try:
        lib = ctypes.CDLL(
            os.environ["IRONMULE_KG_LIB"], mode=os.RTLD_NOLOAD | os.RTLD_NOW
        )
        read = lib.im_w4_repacked_bytes
        read.argtypes = []
        read.restype = ctypes.c_size_t
        value = read()
    except (OSError, AttributeError):
        return None
    if type(value) is not int or not 0 <= value <= spec["proposal"]["repack"]:
        raise InvalidRequest("W4 copies exceed the planned resident set")
    return value


def width_cost(spec):
    """The width child must reserve the same resident bytes as the gate."""
    if spec is None or not spec["library"]:
        return 0
    proposal = spec["proposal"]
    os.environ["IRONMULE_GGML_MAX_SEQS"] = str(proposal["width_limit"])
    return proposal["workspace"] + proposal["repack"]
