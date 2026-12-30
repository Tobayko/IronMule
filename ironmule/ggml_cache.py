"""Authenticate private GGML qualification caches, never serving requests.

A damaged or foreign cache is a miss. The signing key stays outside the
data directory, under the same local account. This protects copied or
modified cache entries, not a compromised account that owns both paths.
No key or authenticator is handed to an inference or compiler subprocess.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import stat
from pathlib import Path

from ironmule_product import state
from ironmule_product.errors import StateError

_VERSION = "ironmule.ggml.local/1"
_FIELD = "_local_auth"
_LIMIT = 2 * 1024 * 1024
_MISS = (StateError, OSError, TypeError, ValueError, RuntimeError, OverflowError)


def _encode(value):
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _bytes(path, limit):
    state._regular_or_missing(path)
    fd = state._open_state_file(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversized cache record")
    return data


def _secret(folder, *, create):
    # Sibling to the cache. Neither copying the cache nor replacing a stage
    # subdirectory can supply its own trusted key.
    directory = folder.with_name(f".{folder.name}.ggml-auth")
    path = directory / "local.key"
    with state._locked(directory):
        if os.path.lexists(path):
            try:
                return _decode_key(_bytes(path, 67))
            except ValueError:
                if not create:
                    raise
        elif not create:
            raise ValueError("missing local cache key")
        # A *freshly measured* result can replace a malformed private
        # key. Old records remain unusable. Unsafe files still fail closed.
        key = secrets.token_bytes(32)
        state._atomic_write(path, key.hex())
        return key


def _decode_key(raw):
    value = json.loads(raw)
    if not isinstance(value, str) or len(value) != 64 or raw != _encode(value) + b"\n":
        raise ValueError("invalid local cache key")
    secret = bytes.fromhex(value)
    if len(secret) != 32:
        raise ValueError("invalid local cache key length")
    return secret


def private_root(cache: Path) -> Path | None:
    """Keep retired, read-accessible caches intact. Use a new private child for them."""
    try:
        if cache.absolute() != cache.resolve():
            return None
        if cache.exists():
            info = cache.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o022
            ):
                return None
            if info.st_mode & 0o077:
                cache = cache / "authenticated-v1"
        if cache.exists():
            state._ensure_directory(cache)
        return cache
    except _MISS:
        return None


def _tag(path, role, content, *, create, binding):
    from . import ggml_engine as engine

    nested = role == "stage" and path.parent.name.startswith("stages-")
    root = path.parent.parent if nested else path.parent
    if path.absolute() != path.resolve():
        raise ValueError("redirected qualification data")
    state._ensure_directory(root)
    state._ensure_directory(path.parent)
    key = _secret(root, create=create)
    # The file names bind gate_key, the width policy or the checkpoint
    # label. Also invalidate data if the local decision code has changed.
    sources = (
        "ggml_engine.py",
        "ggml_cache.py",
        "ggml_gate_checkpoint.py",
        "ggml_binary.py",
        "gguf_tokenizer.py",
        "numeric_choice.py",
        "factual_gate.py",
        "prefill_trial.py",
        "pilot.py",
        "gpu_experience.py",
    )
    versions = [engine.file_sha256(str(Path(__file__).with_name(k))) for k in sources]
    context = [_VERSION, role, str(path.absolute()), binding, versions]
    return hmac.digest(key, _encode(context) + b"\n" + _encode(content), "sha256").hex()


def load(path: Path, role: str, *, binding=None):
    """Treat legacy, noncanonical and torn files as misses, including duplicate keys."""
    try:
        if path.absolute() != path.resolve() or not path.is_file():
            return None
        raw = _bytes(path, _LIMIT)
        result = json.loads(raw)
        if not isinstance(result, dict) or raw != _encode(result) + b"\n":
            return None
        tag = result.pop(_FIELD, None)
        if isinstance(tag, str) and hmac.compare_digest(
            tag, _tag(path, role, result, create=False, binding=binding)
        ):
            return result
    except _MISS:
        return None
    return None


def save(path: Path, role: str, record: dict, *, binding=None) -> bool:
    """Only call with freshly measured, validated data. Never upgrade a legacy cache."""
    try:
        if not isinstance(record, dict) or _FIELD in record:
            return False
        tag = _tag(path, role, record, create=True, binding=binding)
        state._atomic_write(path, {**record, _FIELD: tag}, compact_limit=_LIMIT)
        return True
    except _MISS:
        return False


def matches_gate(record, *, key, machine, gate_version, factual_version, bound):
    """Check that the last passing row actually justifies the stored choice."""
    if not isinstance(record, dict):
        return False
    try:
        chosen = record["tried"][-1]
        lower, upper = record["interval"]
        return (
            record["ran"] is record["passes"] is chosen["passes"] is True
            and record["key"] == key
            and record["machine"] == machine
            and record["gate_version"] == gate_version
            and record["factual_version"] == factual_version
            and record["bound"] == bound
            and type(lower) in (float, int)
            and type(upper) in (float, int)
            and 0 < lower <= upper <= bound
            and all(
                record[k] == chosen[k]
                for k in ("settings", "ratio", "chunks", "interval")
            )
            and (
                chosen.get("basis") == "identical_reference"
                or chosen["factual"]["passes"] is True
            )
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return False
