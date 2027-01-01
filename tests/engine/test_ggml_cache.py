"""Restart qualification is reusable only for this measured configuration."""

import json
import os
import secrets
import subprocess
from collections import Counter
from types import SimpleNamespace

import pytest

from ironmule import ggml_binary
from ironmule import ggml_cache as cache
from ironmule import ggml_engine as engine
from ironmule import ggml_gate_checkpoint as checkpoints
from ironmule.numeric_choice import CHUNKS
from ironmule_product import state
from tests.engine.test_ggml_engine import _fake_gate_children


def _gate(monkeypatch, tmp_path):
    sha = engine.file_sha256
    _fake_gate_children(monkeypatch, [2.0] * CHUNKS)
    monkeypatch.setattr(engine, "file_sha256", sha)
    monkeypatch.setattr(engine, "fa1_version", lambda: 0)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": "1" * 64})
    hardware = ["gpu-A"]
    monkeypatch.setattr(engine, "machine_key", lambda: hardware[0])
    calls = Counter()
    run = subprocess.run

    def count(command, **kw):
        calls[command[2]] += 1
        return run(command, **kw)

    monkeypatch.setattr(subprocess, "run", count)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    vocab = tokenizer / "tokenizer.json"
    vocab.write_text("one")
    folder = tmp_path / "cache"

    def gate(**options):
        return engine.gate(str(tokenizer), str(model), cache=folder, **options)

    return gate, folder, model, vocab, hardware, calls


def test_progress_distinguishes_new_stages_signed_resume_and_full_cache(monkeypatch, tmp_path):
    gate, folder, _, _, hardware, calls = _gate(monkeypatch, tmp_path)
    events = []
    def observe(*event):
        events.append(event)
        return {"passes": False}  # the observer's return value grants no authority

    measured = gate(progress=observe)
    assert measured["passes"] and events == [
        ("tokenize", 0, 0), ("reference", 0, 0), ("tuning", 0, 0), ("candidate", 1, 2)]
    events.clear()
    assert gate(progress=observe) == measured and events == [("cached", 0, 0)]
    # Corrupt the aggregate. Only authenticated child records may be reused.
    next(folder.glob("*.json")).write_bytes(b"partial")
    events.clear()
    assert gate(progress=observe)["passes"]
    assert events.count(("checkpoint", 0, 0)) == 3 and ("cached", 0, 0) not in events
    assert calls[engine.GATE_CANDIDATE] == 2
    hardware[0] = "gpu-B"
    events.clear()
    assert gate(progress=observe)["passes"]
    assert all(event[0] not in ("checkpoint", "cached") for event in events)
    assert calls[engine.GATE_CANDIDATE] == 4


def test_progress_cannot_hide_a_lost_answer_or_interfere_with_fallback(monkeypatch, tmp_path, capsys):
    from ironmule_product.cli import _qualify_ggml_kernels, _show_gate_progress

    _fake_gate_children(monkeypatch, [2.0] * CHUNKS, factual_regression=True)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(engine, "fa1_version", lambda: 0)
    model = str(tmp_path / "private.gguf")
    def broken_console(*event):
        _show_gate_progress(*event)
        raise BrokenPipeError()

    result = _qualify_ggml_kernels(model, model, tmp_path / "cache", progress=broken_console)
    assert [row["passes"] for row in result["tried"]] == [False, True]
    assert result["settings"] == engine.DEFAULT_SETTINGS
    output = capsys.readouterr()
    assert "Checking option 1 of 2" in output.err and "accuracy fell" in output.err
    assert "Keeping the original reference settings" in output.err
    assert "private" not in output.err and "private" not in output.out
    assert json.loads(output.out)["ggml_gate"]["passes"] is True


def test_api_rotation_reuses_measurement_but_changed_dispatch_invalidates_it(
    monkeypatch, tmp_path
):
    gate, _, _, _, _, calls = _gate(monkeypatch, tmp_path)
    monkeypatch.setenv("IRONMULE_API_KEY", secrets.token_urlsafe())
    original = gate()
    monkeypatch.setenv("IRONMULE_API_KEY", secrets.token_urlsafe())
    assert gate() == original and calls[engine.GATE_IDS] == 1
    monkeypatch.setenv("IRONMULE_CUBLAS_MIN_ROWS", "67")
    assert gate()["passes"] and calls[engine.GATE_IDS] == 2
    assert calls[engine.TUNE_CHILD] == 2


def test_reuse_requires_same_hardware_model_tokenizer_and_runtime(
    monkeypatch, tmp_path
):
    gate, _, model, vocab, gpu, calls = _gate(monkeypatch, tmp_path)
    first = gate()
    assert first["passes"] and gate() == first and calls[engine.GATE_IDS] == 1
    gpu[0] = "gpu-B"
    second = gate()
    assert second["machine"] == "gpu-B" and second["key"] != first["key"]
    gpu[0] = "gpu-A"
    assert gate() == first and calls[engine.GATE_IDS] == 2
    vocab.write_text("two")
    assert gate()["passes"] and calls[engine.GATE_IDS] == 3
    monkeypatch.setenv("IRONMULE_GGML_THREADS", "99")
    assert gate()["passes"] and calls[engine.GATE_IDS] == 4
    model.write_bytes(b"changed")
    assert gate()["key"] != first["key"] and calls[engine.GATE_IDS] == 5
    assert calls[engine.TUNE_CHILD] == 5


@pytest.mark.parametrize(
    "role,expected", [("reference", 0), ("tuning", 1), ("candidate", 2)]
)
def test_mid_gate_device_change_never_saves_a_passing_decision(
    monkeypatch, tmp_path, role, expected
):
    gate, folder, _, _, gpu, calls = _gate(monkeypatch, tmp_path)
    run = subprocess.run

    def change(command, **kw):
        part = "tuning" if command[2] == engine.TUNE_CHILD else "tokenize"
        if command[2] == engine.GATE_CANDIDATE:
            part = "reference" if json.loads(kw["input"])["reference"] else "candidate"
        if part == role:
            gpu[0] = "gpu-B"
        return run(command, **kw)

    monkeypatch.setattr(subprocess, "run", change)
    result = gate()
    assert (
        result["passes"] is False and result["diagnostic"]["stage"] == "model_changed"
    )
    assert not list(folder.glob("*.json"))
    gpu[0] = "gpu-A"
    monkeypatch.setattr(subprocess, "run", run)
    before = calls[engine.GATE_CANDIDATE]
    checked = gate()
    assert checked["passes"]
    assert checked["checkpoint_stages"] == {
        "reused": expected,
        "measured": 3 - expected,
    }
    assert calls[engine.GATE_CANDIDATE] - before == (2 if role == "reference" else 1)


@pytest.mark.parametrize("fail", [False, True])
def test_width_change_during_probe_cannot_return_a_fallback_or_cache(
    monkeypatch, tmp_path, fail
):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    gpu = ["first"]
    folder = tmp_path / "cache"

    def move(*a, **kw):
        gpu[0] = "second"
        return SimpleNamespace(returncode=int(fail), stdout='{"cell_bytes":2000}')

    monkeypatch.setattr(engine, "machine_key", lambda: gpu[0])
    monkeypatch.setattr(engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(subprocess, "run", move)
    with pytest.raises(ValueError, match="changed during width"):
        engine.choose_sequences(str(model), {}, cache=folder)
    assert not list(folder.glob("*.json"))


def test_changed_summary_rechecks_acceptance_without_discarding_untouched_stages(
    monkeypatch, tmp_path
):
    gate, folder, _, _, _, calls = _gate(monkeypatch, tmp_path)
    original = gate()
    path = folder / (original["key"] + ".json")
    assert "_local_auth" not in original
    raw = json.loads(path.read_bytes())
    raw.update(interval=[100, 300], ratio=150, passes=True)
    path.write_bytes(cache._encode(raw) + b"\n")
    checked = gate()
    assert checked["passes"] and checked["ratio"] == original["ratio"] != 150
    assert calls[engine.GATE_IDS] == 2
    assert calls[engine.TUNE_CHILD] == 1 and checked["checkpoint_stages"]["reused"] >= 3
    assert gate() == checked and calls[engine.GATE_IDS] == 2


def test_width_requires_local_proof_and_rejects_larger_than_measured_plan(
    monkeypatch, tmp_path
):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    folder = tmp_path / "cache"
    calls = []

    def measure(command, **kwargs):
        calls.append(command[2])
        record = (
            {"cell_bytes": 1000}
            if command[2] == engine.CELL_CHILD
            else {"rates": {"8": 50, "16": 80, "32": 81, "64": 81}, "step_s": {}}
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps(record))

    monkeypatch.setattr(subprocess, "run", measure)
    monkeypatch.setattr(engine, "machine_key", lambda: "fixed")
    monkeypatch.setattr(engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(engine, "memory_bytes", lambda: (16 << 30, 16 << 30))

    def width():
        return engine.choose_sequences(str(model), {}, cache=folder)

    original = width()
    assert width() == original and original["sequences"] == 16
    (path,) = folder.glob("width-*.json")
    old_calls = list(calls)
    invalid = {**original, "sequences": 65}
    # Even a locally authored, internally inconsistent plan must be discarded.
    binding = checkpoints.binding(folder, str(model), str(model))
    assert cache.save(path, "width", invalid, binding=binding)
    assert width()["sequences"] == 16 and calls == old_calls * 2
    raw = json.loads(path.read_bytes())
    raw.update(sequences=32)  # legal width, unmeasured change
    path.write_bytes(cache._encode(raw) + b"\n")
    assert width()["sequences"] == 16 and calls == old_calls * 3


def test_resigning_a_public_stage_digest_is_insufficient(tmp_path):
    folder = tmp_path / "stages-measured"
    label = {"role": "tune"}
    counts = {"reused": 0, "measured": 0}

    def call():
        return checkpoints.stage(
            folder,
            label,
            lambda: ({"rate": 12}, ""),
            counts,
            lambda row: row["rate"] > 0,
        )

    assert call() == call() == ({"rate": 12}, "")
    (path,) = folder.glob("*.json")
    altered = json.loads(path.read_bytes())
    altered["output"] = {"rate": 999}
    altered["digest"] = checkpoints._digest([folder.name, label, altered["output"]])
    path.write_bytes(cache._encode(altered) + b"\n")
    assert call() == ({"rate": 12}, "")
    assert counts == {"reused": 1, "measured": 2}


def test_missing_local_key_legacy_cache_and_unsafe_paths_force_fresh_measurement(
    tmp_path,
):
    root = tmp_path / "old"
    root.mkdir()
    root.chmod(0o755)
    legacy = root / "cached.json"
    legacy.write_text('{"passes":true}')
    folder = cache.private_root(root)
    assert folder.parent == root and not folder.exists()
    assert root.stat().st_mode & 0o777 == 0o755 and cache.load(legacy, "gate") is None
    path = folder / legacy.name
    assert cache.save(path, "gate", {"n": 1})
    assert folder.stat().st_mode & 0o077 == 0
    (key,) = root.glob(".*.ggml-auth/local.key")
    assert key.stat().st_mode & 0o077 == 0 and not key.is_relative_to(folder)
    original = path.read_bytes()
    copy = folder / "copy.json"
    copy.write_bytes(original)
    copy.chmod(0o600)
    assert cache.load(copy, "gate") is None and cache.load(path, "stage") is None
    key.unlink()
    assert cache.load(path, "gate") is None and not key.exists()
    assert cache.save(copy, "gate", {"n": 2}) and cache.load(path, "gate") is None
    key.write_bytes(b"torn")
    assert cache.load(copy, "gate") is None and key.read_bytes() == b"torn"
    assert cache.save(copy, "gate", {"n": 4}) and cache.load(copy, "gate") == {"n": 4}
    assert cache.load(path, "gate") is None
    key.unlink()
    key.symlink_to(legacy)
    assert cache.load(copy, "gate") is None and not cache.save(copy, "gate", {"n": 3})
    assert legacy.read_text() == '{"passes":true}' and path.read_bytes() == original
    root.chmod(0o777)
    assert cache.private_root(root) is None


def test_torn_oversized_and_duplicate_json_records_are_misses(tmp_path):
    path = tmp_path / "cache" / "record.json"
    assert cache.save(path, "gate", {"n": 1})
    raw = path.read_bytes()
    for data in (raw[:-3], b" " * (cache._LIMIT + 1), b'{"n":1,' + raw[1:]):
        path.write_bytes(data)
        assert cache.load(path, "gate") is None
    path.write_bytes(raw)
    assert cache.load(path, "gate") == {"n": 1}
    link = path.with_suffix(".linked")
    os.link(path, link)
    assert cache.load(path, "gate") is None and not cache.save(link, "gate", {"n": 2})
    assert path.read_bytes() == raw


def test_interrupted_replacement_keeps_previous_authenticated_record(
    tmp_path, monkeypatch
):
    path = tmp_path / "cache" / "record.json"
    assert cache.save(path, "gate", {"n": 1})

    def interrupt(*args):
        raise OSError("simulated write error")

    monkeypatch.setattr(state.os, "replace", interrupt)
    assert not cache.save(path, "gate", {"n": 2})
    assert cache.load(path, "gate") == {"n": 1}
    assert list(path.parent.iterdir()) == [path]
