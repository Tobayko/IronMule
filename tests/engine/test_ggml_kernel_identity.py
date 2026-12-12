"""GGUF cache identities for stock, generated kernels and native device placement."""
import json
import subprocess
from types import SimpleNamespace

from ironmule import ggml_binary
from ironmule import ggml_engine as ge


def test_gate_key_with_stable_native_runtime_binds_offload_split_and_kernel(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"test GGUF")
    library = tmp_path / "custom.so"
    monkeypatch.setattr(ge, "ggml_devices", lambda: ())
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": "fixed-native-runtime"})
    monkeypatch.delenv("IRONMULE_KG_LIB", raising=False)
    monkeypatch.delenv("IRONMULE_KG5", raising=False)
    monkeypatch.setenv("IRONMULE_GGML_SPLIT", "layer")
    monkeypatch.setenv("IRONMULE_GGML_GPU_LAYERS", "0")

    def key():
        return ge.gate_key(str(gguf), str(gguf))

    stock_cpu = key()
    monkeypatch.setenv("IRONMULE_GGML_GPU_LAYERS", "999")
    stock_gpu = key()
    monkeypatch.setenv("IRONMULE_GGML_SPLIT", "row")
    split_gpu = key()
    monkeypatch.setenv("IRONMULE_KG_LIB", str(library))
    unresolved = key()
    assert ge._kernel_digest() is None
    library.write_bytes(b"one")
    first = key()
    library.write_bytes(b"two")
    second = key()
    assert len({stock_cpu, stock_gpu, split_gpu, unresolved, first, second}) == 6


def test_width_cache_requires_current_generated_library_bytes(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"model")
    library = tmp_path / "custom.so"
    monkeypatch.setenv("IRONMULE_KG_LIB", str(library))
    monkeypatch.setattr(ge, "machine_key", lambda: "fixed")
    monkeypatch.setattr(ge, "gpu_layers", lambda: 0)
    monkeypatch.setattr(ge, "memory_bytes", lambda: (16 << 30, 16 << 30))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv[2])
        data = {"cell_bytes": 1024}
        if argv[2] == ge.WIDTH_CHILD:
            data.update(rates={str(w): 1.0 for w in ge.WIDTHS}, step_s={})
        return SimpleNamespace(returncode=0, stdout=json.dumps(data), stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    cache = tmp_path / "cache"
    library.write_bytes(b"one")
    ge.choose_sequences(str(gguf), cache=cache)
    ge.choose_sequences(str(gguf), cache=cache)
    assert len(calls) == 2
    library.write_bytes(b"two")
    ge.choose_sequences(str(gguf), cache=cache)
    assert len(calls) == 4
    library.unlink()
    ge.choose_sequences(str(gguf), cache=cache)
    ge.choose_sequences(str(gguf), cache=cache)
    assert len(calls) == 8
    assert len(list(cache.glob("width-*.json"))) == 2


def test_prefill_plan_and_library_changes_invalidate_gate_and_width_keys(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setattr(ge, "ggml_devices", lambda: ())
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": "fixed-native-runtime"})
    for key in ("IRONMULE_ROTATE", "IRONMULE_LT_LIB", "IRONMULE_LT_PLAN", "IRONMULE_KG_LIB"):
        monkeypatch.delenv(key, raising=False)
    keys = [ge.machine_key()]
    for mode in ("1", "2", "3"):
        monkeypatch.setenv("IRONMULE_ROTATE", mode)
        keys.append(ge.machine_key())
    monkeypatch.setenv("IRONMULE_ROTATE", "unknown")
    with pytest.raises(ValueError, match="ROTATE"):
        ge.machine_key()
    monkeypatch.setenv("IRONMULE_ROTATE", "1")
    plugin, plan = tmp_path / "lt.so", tmp_path / "lt.plan"
    plugin.write_text("one")
    plan.write_text("a")
    monkeypatch.setenv("IRONMULE_LT_LIB", str(plugin))
    with pytest.raises(ValueError, match="LT_PLAN"):
        ge.machine_key()
    monkeypatch.setenv("IRONMULE_LT_PLAN", str(plan))
    keys.append(ge.machine_key())
    plan.write_text("b")
    keys.append(ge.machine_key())
    plugin.write_text("two")
    keys.append(ge.machine_key())
    assert len(set(keys)) == len(keys)


def test_wide_prefill_needs_down_and_query_even_with_other_dispatches(monkeypatch, tmp_path):
    from ironmule import prefill_trial

    monkeypatch.setenv("IRONMULE_ROTATE", "5")
    for option in ("IRONMULE_LT_LIB", "IRONMULE_LT_PLAN"):
        path = tmp_path / option
        path.write_text("test")
        monkeypatch.setenv(option, str(path))
    trial = prefill_trial.identity()
    counts = {"rotation": 4096, "query": 1024, "down": 1024, "lt": 512}
    assert prefill_trial.verify(trial, counts)
    for key in counts:
        assert not prefill_trial.verify(trial, {**counts, key: 0})
        assert not prefill_trial.verify(trial, {k: v for k, v in counts.items() if k != key})


def test_wide_prefill_prices_only_matching_q8_settings_without_changing_the_reference(monkeypatch):
    import sys

    monkeypatch.setenv("IRONMULE_ROTATE", "5")
    subprocess.run([sys.executable, "-c", """
from ironmule import ggml_engine as ge
assert len(ge.SETTINGS) == 2
assert {row['kv_unified'] for row in ge.SETTINGS} == {True, False}
assert all(row['kv_q8'] and row['flash_attn'] and not row['kv_f32'] for row in ge.SETTINGS)
assert not any(ge.DEFAULT_SETTINGS.values()) and not ge.DEFAULT_SETTINGS.get('kv_q8')
"""], check=True)


def test_bounded_projection_keeps_fp16_and_requires_down_without_query(monkeypatch):
    from ironmule import prefill_trial

    monkeypatch.setenv("IRONMULE_ROTATE", "6")
    monkeypatch.delenv("IRONMULE_LT_LIB", raising=False)
    monkeypatch.delenv("IRONMULE_LT_PLAN", raising=False)
    monkeypatch.setenv("IRONMULE_GGML_PREFIX_REUSE", "0")
    trial = prefill_trial.identity()
    assert trial["prefix_reuse"] is False
    assert prefill_trial.verify(trial, {"rotation": 3072, "down": 1024})
    assert not prefill_trial.verify(trial, {"rotation": 2048})
    monkeypatch.setenv("IRONMULE_GGML_PREFIX_REUSE", "1")
    assert trial != prefill_trial.identity()


def test_short_ffn_uses_fp16_only_within_the_context_limit(monkeypatch):
    import sys

    for mode, ctx, q8 in (("4", 1280, False), ("4", 1281, True), ("5", 1280, True),
                          ("7", 1280, False), ("7", 2048, True), ("8", 1280, False), ("8", 2048, True)):
        monkeypatch.setenv("IRONMULE_ROTATE", mode)
        monkeypatch.setenv("IRONMULE_GGML_SEQ_CTX", str(ctx))
        subprocess.run([sys.executable, "-c", f"""
from ironmule import ggml_engine as ge
assert len(ge.SETTINGS) == 2
assert {{row['kv_unified'] for row in ge.SETTINGS}} == {{True, False}}
assert all(row.get('kv_q8', False) is {q8} for row in ge.SETTINGS)
assert all(row['flash_attn'] and not row['kv_f32'] for row in ge.SETTINGS)
assert not any(ge.DEFAULT_SETTINGS.values())
"""], check=True)


def test_down_threshold_has_its_own_gate_identity(monkeypatch):
    from ironmule import prefill_trial

    for key in ("IRONMULE_LT_LIB", "IRONMULE_LT_PLAN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("IRONMULE_CUBLAS_MIN_ROWS", "128")
    monkeypatch.setenv("IRONMULE_ROTATE", "7")
    trial = prefill_trial.identity()
    assert prefill_trial.verify(trial, {"rotation": 3072, "down": 1024})
    assert not prefill_trial.verify(trial, {"rotation": 2048, "down": 0})
    monkeypatch.setenv("IRONMULE_ROTATE", "4")
    assert trial != prefill_trial.identity()


def test_shared_ffn_activation_needs_a_real_hit_and_a_matching_cache_policy(monkeypatch):
    from ironmule import prefill_trial

    for key in ("IRONMULE_LT_LIB", "IRONMULE_LT_PLAN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("IRONMULE_ROTATE", "8")
    monkeypatch.setenv("IRONMULE_GGML_PREFIX_REUSE", "0")
    trial = prefill_trial.identity()
    assert trial["prefix_reuse"] is False
    counts = {"rotation": 3072, "down": 1024, "reuse": 1024}
    assert prefill_trial.verify(trial, counts)
    for field in counts:
        assert not prefill_trial.verify(trial, {**counts, field: 0})
        assert not prefill_trial.verify(trial, {k: v for k, v in counts.items() if k != field})
    monkeypatch.setenv("IRONMULE_GGML_PREFIX_REUSE", "1")
    assert trial != prefill_trial.identity()
    monkeypatch.setenv("IRONMULE_ROTATE", "7")
    assert not prefill_trial.verify(prefill_trial.identity(), counts)
