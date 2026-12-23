"""Mixed HTTP startup. Use real files and real reads, with no inference or device claims."""
from __future__ import annotations

import builtins
import hashlib
import json
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from ironmule import ggml_engine, gguf_tokenizer
from ironmule_product import ggml_bridge, worker


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "weights.gguf"
    payload = b"x" * (1 << 20) + b"tail"
    path.write_bytes(payload)
    revision = "sha256:" + hashlib.sha256(payload).hexdigest()
    # Preheat the normal cache. The mixed worker must still do its own read.
    assert gguf_tokenizer.gguf_revision(str(path)) == revision
    return path, revision


def _check_closed(fd):
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not any(t.name.startswith("gguf-sha") for t in threading.enumerate())


def test_independent_read_overlaps_and_is_not_satisfied_by_the_parent_cache(model, monkeypatch):
    weights, revision = model
    started, release = threading.Event(), threading.Event()
    real = ggml_engine._hash_contents
    hashes = []

    def paused(path, identity):
        with open(path, "rb") as stream:
            assert stream.read(1) == b"x"
            started.set()
            assert release.wait(5)
        hashes.append(real(path, identity))
        return hashes[-1]

    monkeypatch.setattr(ggml_engine, "_hash_contents", paused)
    with ExitStack() as stack:
        trial = ggml_bridge._TrialGguf(str(weights), revision, stack)
        assert started.wait(5)
        fd = trial._fd
        assert not trial._result.done()
        # The native reader gets an independent offset on the same inode.
        with open(trial.native, "rb") as native:
            assert os.path.samestat(weights.stat(), os.fstat(native.fileno()))
            assert native.read() == weights.read_bytes()
        release.set()
        assert trial.digest() == revision.removeprefix("sha256:")
        assert hashes == [trial.digest()]
    _check_closed(fd)


@pytest.mark.parametrize("kind", ["replacement", "overwrite", "truncate", "missing", "symlink"])
def test_completed_hash_cannot_authorize_changed_file(model, kind):
    path, revision = model
    with ExitStack() as stack:
        trial = ggml_bridge._TrialGguf(str(path), revision, stack)
        assert trial.digest() == revision[7:]
        info = path.stat()
        if kind == "replacement":
            other = path.with_suffix(".other")
            other.write_bytes(path.read_bytes())
            os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
            other.replace(path)
        elif kind == "overwrite":
            with path.open("r+b") as output:
                output.seek(-1, os.SEEK_END)
                output.write(b"!")
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
            assert path.stat().st_size == info.st_size
            assert path.stat().st_mtime_ns == info.st_mtime_ns
        elif kind == "truncate":
            path.write_bytes(b"x")
        elif kind == "symlink":
            target = path.rename(path.with_suffix(".other"))
            path.symlink_to(target)
        else:
            path.unlink()
        with pytest.raises(OSError):
            trial.digest()
    _check_closed(trial._fd)


@pytest.mark.parametrize("kind", ["symlink", "empty", "fifo", "dir"])
def test_bad_path_rejected_before_thread(model, kind, monkeypatch):
    path, revision = model
    other = path.with_name("bad.gguf")
    if kind == "symlink":
        other.symlink_to(path)
    elif kind == "fifo":
        os.mkfifo(other)
    elif kind == "empty":
        other.touch()
    else:
        other.mkdir()
    monkeypatch.setattr(ggml_engine, "_hash_contents", lambda *_: pytest.fail("unexpected read"))
    with ExitStack() as stack, pytest.raises((OSError, ValueError)):
        ggml_bridge._TrialGguf(str(other), revision, stack)


@pytest.fixture
def backend(model, monkeypatch):
    weights, revision = model
    controls = SimpleNamespace(fail=None, reads=[], closed=[], events=[], paths=[], engine=[], on_load=None)
    for key in list(os.environ):
        if key.startswith("IRONMULE_MOE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("IRONMULE_MOE_LOAD", "pinned-gguf-v1")
    monkeypatch.setenv("IRONMULE_W4", "0")
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.delenv("IRONMULE_KG_LIB", raising=False)
    initial = weights.read_bytes()
    original = ggml_engine._hash_contents

    def hashing(path, identity):
        controls.reads.append(path)
        if controls.fail == "read":
            raise OSError("read failure")
        return original(path, identity)

    def vocab(path):
        controls.paths.append(path)
        if controls.fail == "vocab":
            raise ValueError("unreadable")
        if controls.fail == "swap":
            weights.rename(weights.with_suffix(".other"))
            weights.write_bytes(b"other")
        return SimpleNamespace(
            encode=lambda *a, **k: [2 if controls.fail == "tokens" else 1],
            eos_token_ids=[3], close=lambda: controls.closed.append("vocab"),
        )

    def load(path, **kwargs):
        if controls.on_load is not None:
            controls.on_load()
        controls.paths.append(path)
        controls.engine.append(Path(path).read_bytes() == initial)
        if controls.fail == "load":
            raise RuntimeError("load failure")
        return SimpleNamespace(
            gpu_layers=0, tokenize=lambda text: [1], eog=lambda t: t == 3 and controls.fail != "eos",
            close=lambda: controls.closed.append("engine"),
        )

    def snapshot(bridge):
        if controls.fail == "late":
            weights.write_bytes(b"replaced after hashing")
        return {"sha": bridge.gguf_sha256}

    monkeypatch.setattr(ggml_engine, "_hash_contents", hashing)
    monkeypatch.setattr(ggml_engine, "gpu_offload", lambda: False)
    monkeypatch.setattr(ggml_engine, "GgmlEngine", load)
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", vocab)
    monkeypatch.setattr(ggml_bridge.GgmlBridge, "metadata", snapshot)
    monkeypatch.setattr(worker, "_detokenizer_pool", lambda _: SimpleNamespace(prepare=lambda _: None))
    monkeypatch.setattr(worker, "_receiver", lambda commands, *_: commands.put(None))
    monkeypatch.setattr(worker, "_startup_telemetry", lambda *_: {})
    monkeypatch.setattr(worker, "_sources_digest", lambda: "0" * 64)
    monkeypatch.setattr(worker, "_cpu_blas_status", dict)
    monkeypatch.setattr(worker, "_apply_cuda_cache_limit", lambda _: None)

    def emit(event):
        if event["type"] == "ready" and "IRONMULE_MOE_LOAD" in os.environ:
            _check_closed(int(controls.paths[0].split("/")[-1]))
        controls.events.append(event)

    monkeypatch.setattr(worker, "_emit", emit)
    controls.args = [
        "--execution-variant", "current_engine", "--engine-configuration", "ggml",
        "--ggml-gguf", str(weights), "--ggml-gate", '{"passes":true}',
        "--spec", json.dumps({"snapshot_path": str(weights), "revision": revision}),
    ]
    return controls


def test_worker_binds_both_readers_before_ready(backend, model):
    assert worker.main(backend.args) == 0
    assert [e["type"] for e in backend.events] == ["ready"]
    assert backend.events[0]["engine"] == {"sha": model[1][7:]}
    assert backend.engine == [True]
    assert len(backend.reads) == 1 and backend.reads * 2 == backend.paths
    assert backend.paths[0].startswith("/proc/self/fd/")
    assert backend.closed == ["engine", "vocab"]


@pytest.mark.parametrize("kind", ["vocab", "load", "read", "swap", "tokens", "eos", "late", "revision", "gate"])
def test_failed_trial_never_reports_ready(backend, model, kind):
    backend.fail = kind
    if kind == "revision":
        backend.args[-1] = backend.args[-1].replace(model[1], "sha256:" + "0" * 64)
    if kind == "gate":
        backend.args[-3] = '{"passes":false}'
    assert worker.main(backend.args) == 1
    assert [e["type"] for e in backend.events] == ["error"]
    assert backend.events[0]["code"] == "backend_unavailable"
    if kind == "swap":
        assert backend.engine == [True]  # Same pinned bytes, even while the pathname points elsewhere.
    assert backend.closed == ([] if kind == "vocab" else ["vocab"] if kind in {"load", "gate"}
                              else ["engine", "vocab"])
    _check_closed(int(backend.paths[0].split("/")[-1]))


@pytest.mark.parametrize("kind", ["mode", "reduction", "w4", "kernel", "speculate", "path"])
def test_mixed_load_is_never_an_implicit_fallback(backend, monkeypatch, kind):
    if kind == "speculate":
        backend.args.append("--speculate")
    elif kind == "path":
        backend.args[5] += ".other"
    else:
        key = {"mode": "MOE_LOAD", "reduction": "GGML_REDUCTION_TRIAL", "w4": "W4", "kernel": "KG_LIB"}[kind]
        monkeypatch.setenv("IRONMULE_" + key, "wrong")
    assert worker.main(backend.args) == 1
    assert backend.events[0]["type"] == "error"
    assert backend.paths == backend.reads == []


def test_regular_worker_still_uses_normal_path_and_cached_revision(backend, model, monkeypatch):
    monkeypatch.delenv("IRONMULE_MOE_LOAD")
    assert worker.main(backend.args) == 0
    assert backend.paths == [str(model[0])] * 2
    assert backend.events[0]["engine"] == {"sha": model[1][7:]}
    assert backend.reads == []


def test_replacement_while_joining_background_reader_blocks_ready(backend, model, monkeypatch):
    weights = model[0]

    class SwappingStack(ExitStack):
        swapped = False

        def close(self):
            super().close()
            if not self.swapped:
                other = weights.with_suffix(".other")
                other.write_bytes(weights.read_bytes())
                other.replace(weights)
                self.swapped = True

    monkeypatch.setattr(worker, "ExitStack", SwappingStack)
    assert worker.main(backend.args) == 1
    assert [e["type"] for e in backend.events] == ["error"]
    assert backend.closed == ["engine", "vocab"]
    _check_closed(int(backend.paths[0].split("/")[-1]))

def test_backend_is_loading_while_full_hash_still_has_real_bytes_to_read(backend, monkeypatch):
    hashed, loading = threading.Event(), threading.Event()
    real_open = builtins.open
    blocks = []

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            # The second real read comes after digest.update(first_block).
            if len(blocks) == 1:
                hashed.set()
                assert loading.wait(5)
            chunk = self.stream.read(size)
            blocks.append(len(chunk))
            return chunk

    def observe(path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if threading.current_thread().name.startswith("gguf-sha") and path == backend.reads[-1]:
            return Reader(stream)
        return stream

    def load():
        assert hashed.wait(5)
        loading.set()

    backend.on_load = load
    monkeypatch.setattr(builtins, "open", observe)
    assert worker.main(backend.args) == 0
    assert blocks == [1 << 20, 4, 0]
    assert [event["type"] for event in backend.events] == ["ready"]
