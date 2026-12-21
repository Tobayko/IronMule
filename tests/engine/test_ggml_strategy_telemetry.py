"""A worker reports strategy flags only for its mapped CUDA image."""

import ctypes
import io
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from ironmule import ggml_binary
from ironmule_product.ggml_bridge import (
    GgmlBridge,
    _layout_counter,
    _native_strategy,
    _stripe_counter,
)
from lab.portable_gpu import trial_worker


@pytest.fixture(params=[False, True], ids=["legacy", "ttft"])
def strategy(request):
    plan = {"tile": 48, "stripe": 32, "rows": 4, "graph": 1, "packed": 0, "ordered": 1}
    if request.param:
        plan.update(burst=1, triple=0, gather=2)
    return plan


def test_native_strategy_uses_mapped_image_and_matching_runtime_flags(tmp_path, monkeypatch, strategy):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    library = tmp_path / "libggml-cuda.so"
    marker = json.dumps(json.dumps(strategy, sort_keys=True))
    subprocess.run([compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(library)], check=True,
                   text=True, input=f"const char *ironmule_strategy_json(void) {{ return {marker}; }}")
    loaded = ctypes.CDLL(str(library))
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(library), None)])
    bound = SimpleNamespace(ironmule_strategy_json=lambda: b"{}")
    engine = SimpleNamespace(L=SimpleNamespace(_lib=bound), gpu_layers=1)
    for field, key in trial_worker.STRATEGY_ENV.items():
        if field in strategy:
            monkeypatch.setenv(key, str(strategy[field]))
        else:
            monkeypatch.delenv(key, raising=False)
    assert _native_strategy(engine) == strategy
    assert _layout_counter(engine, strategy) is None
    assert loaded.ironmule_strategy_json is not None
    monkeypatch.setenv("IRONMULE_MOE_PACKED", "1")
    with pytest.raises(ValueError, match="strategy flags differ"):
        _native_strategy(engine)


def test_stock_has_no_strategy_and_rejects_strategy_flags(monkeypatch):
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [])
    for key in trial_worker.STRATEGY_ENV.values():
        monkeypatch.delenv(key, raising=False)
    engine = SimpleNamespace(L=SimpleNamespace(_lib=object()), gpu_layers=1)
    assert _native_strategy(engine) is None
    assert _layout_counter(engine, None) is None
    monkeypatch.setenv("IRONMULE_MOE_PACKED", "0")
    with pytest.raises(ValueError, match="strategy marker missing"):
        _native_strategy(engine)


def test_snapshot_contains_image_strategy_only_when_present(monkeypatch, strategy):
    ggml = {"gate": {"passes": True}, "gguf_sha256": "a" * 64, "gpu_layers": 1, "settings": {},
            "trial": {"argmax_on_device": True, "compact": 1, "fallback": 0}}
    monkeypatch.setattr(trial_worker, "urlopen", lambda *a, **k: io.BytesIO(
        json.dumps({"ready": True, "ggml": ggml}).encode()))
    url = "http://127.0.0.1:8000"
    assert "strategy" not in trial_worker.snapshot(url)
    ggml["strategy"] = strategy
    assert trial_worker.snapshot(url)["strategy"] == strategy
    ggml["strategy"] = {**strategy, "graph": 2}
    with pytest.raises(ValueError, match="invalid bounded strategy"):
        trial_worker.snapshot(url)


@pytest.fixture
def layout_plan():
    from ironmule import layout_codegen, ttft_policy

    layout = {"bits": [0, 1, 2], "sha256": layout_codegen.digest((0, 1, 2)),
              "parent": "1"*64, "routing": "2"*64}
    return dict(ttft_policy.DEFAULT, stripe=8, layout=layout)


def _layout_image(tmp_path, plan, *, digest=True, calls=True, marker=True):
    # Exercise the actual registry lookup, dladdr and RTLD_NOLOAD on a local CPU library.
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    code = """
        #include <stddef.h>
        void llama_backend_init(void) {}
        void ggml_init(void) {}
        size_t ggml_backend_reg_count(void) { return 1; }
        void *ggml_backend_reg_get(size_t i) { static int reg; return &reg; }
        const char *ggml_backend_reg_name(void *p) { return "CUDA"; }
        long long count = 0;
        int invalid = 0;
    """
    if marker:
        raw = json.dumps(json.dumps(plan, sort_keys=True, separators=(",", ":")))
        code += f"const char *ironmule_strategy_json(void) {{ return {raw}; }}"
    if digest:
        expected = plan["layout"]["sha256"]
        code += f'const char *ironmule_layout_sha256(void) {{ return invalid ? "wrong" : "{expected}"; }}'
    if calls:
        code += "long long ironmule_layout_calls(void) { return count; }"
    if "stripe_map" in plan:
        code += """
            unsigned long long stripe_count[9];
            int ironmule_width_stripe(int i) { return i==4 ? 8 : i==8 ? 32 : 0; }
            int ironmule_striped_calls(unsigned long long *out) {
                for (int i=0; i<9; i++) out[i]=stripe_count[i];
                return !invalid;
            }
        """
    path = tmp_path / "libggml-cuda.so"
    subprocess.run([compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)], input=code,
                   text=True, timeout=30, check=True)
    return SimpleNamespace(L=SimpleNamespace(_lib=ctypes.CDLL(str(path))), gpu_layers=1)


@pytest.mark.parametrize("short", [None, 3, 4, "lead", "deep"])
def test_bridge_exposes_live_absolute_layout_calls_and_rechecks_digest(tmp_path, monkeypatch, layout_plan, short):
    from ironmule import ggml_engine

    if short in ("lead", "deep"):
        layout_plan = dict(layout_plan, lead=1 if short == "lead" else 2)
    elif short is not None:
        layout_plan = dict(layout_plan, short=short)
    engine = _layout_image(tmp_path, layout_plan)
    for field, key in trial_worker.STRATEGY_ENV.items():
        if field in layout_plan:
            monkeypatch.setenv(key, str(layout_plan[field]))
        else:
            monkeypatch.delenv(key, raising=False)
    with monkeypatch.context() as mismatch:
        mismatch.setenv("IRONMULE_MOE_SHORT", "4" if short == 3 else "3")
        with pytest.raises(ValueError, match="strategy flags differ"):
            _native_strategy(engine)
    lib = engine.L._lib
    count = ctypes.c_longlong.in_dll(lib, "count")
    invalid = ctypes.c_int.in_dll(lib, "invalid")
    prefill = {"calls": 4}
    engine.summary = lambda: {"steps": {}, "speculation": None, "prefill_batch": prefill}
    engine.tokenize = lambda text: [1]
    engine.eog = lambda token: token == 2
    engine.close = lambda: None
    monkeypatch.setattr(ggml_engine, "GgmlEngine", lambda *a, **k: engine)
    tokenizer = SimpleNamespace(encode=lambda *a, **k: [1], eos_token_ids=[2])
    bridge = GgmlBridge(str(tmp_path / "libggml-cuda.so"), tokenizer, speculate=False)
    try:
        assert bridge.counters()["prefill_batch"] == {"calls": 4, "layout_start": 0, "layout_calls": 0}
        count.value = 2**35 + 39
        assert bridge.counters()["prefill_batch"]["layout_calls"] == count.value
        assert bridge.counters()["prefill_batch"]["layout_calls"] == count.value
        assert prefill == {"calls": 4}
        invalid.value = 1
        with pytest.raises(ValueError, match="digest"):
            bridge.counters()
        invalid.value = 0
        for invalid_count in (39, -1):
            count.value = invalid_count
            with pytest.raises(ValueError, match="counter"):
                bridge.counters()
    finally:
        bridge.close()


@pytest.mark.parametrize(("digest", "calls"), [(True, False), (False, True), (False, False)])
def test_missing_layout_exports_and_unexpected_partial_stock_exports(tmp_path, layout_plan, digest, calls):
    engine = _layout_image(tmp_path, layout_plan, digest=digest, calls=calls)
    with pytest.raises(ValueError, match="missing mapped"):
        _layout_counter(engine, layout_plan)
    if digest or calls:
        for plan in (None, {k: v for k, v in layout_plan.items() if k != "layout"}):
            with pytest.raises(ValueError, match="unexpected"):
                _layout_counter(engine, plan)


def test_stock_without_strategy_rejects_leftover_layout_exports(tmp_path, monkeypatch, layout_plan):
    engine = _layout_image(tmp_path, layout_plan, marker=False)
    for key in trial_worker.STRATEGY_ENV.values():
        monkeypatch.delenv(key, raising=False)
    assert _native_strategy(engine) is None
    with pytest.raises(ValueError, match="unexpected"):
        _layout_counter(engine, None)


def test_layout_counter_rejects_unmapped_symbols_and_invalid_initial_values(tmp_path, monkeypatch, layout_plan):
    engine = _layout_image(tmp_path, layout_plan)
    with pytest.raises(ValueError, match="unexpected"):
        _layout_counter(engine, None)
    count = ctypes.c_longlong.in_dll(engine.L._lib, "count")
    count.value = -1
    with pytest.raises(ValueError, match="counter"):
        _layout_counter(engine, layout_plan)
    count.value = 0
    ctypes.c_int.in_dll(engine.L._lib, "invalid").value = 1
    with pytest.raises(ValueError, match="digest"):
        _layout_counter(engine, layout_plan)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *a, **k: [])
    with pytest.raises(ValueError, match="missing mapped"):
        _layout_counter(engine, layout_plan)


def test_striped_device_abi_requires_mapped_widths_and_monotonic_uint64(tmp_path, layout_plan):
    plan = dict(layout_plan, stripe=0, stripe_map=[0, 8, 32])
    engine = _layout_image(tmp_path, plan)
    with pytest.raises(ValueError, match="differs"):
        _stripe_counter(engine, [0, 32, 8])
    read = _stripe_counter(engine, plan["stripe_map"])
    counters = (ctypes.c_ulonglong * 9).in_dll(engine.L._lib, "stripe_count")
    invalid = ctypes.c_int.in_dll(engine.L._lib, "invalid")
    assert read() == [0] * 9
    counters[4], counters[8] = 2**35 + 39, 78
    assert read() == list(counters)
    invalid.value = 1
    with pytest.raises(ValueError, match="counters"):
        read()
    invalid.value = 0
    for value in (2**35 + 38, 2**63):
        counters[4] = value
        with pytest.raises(ValueError, match="counters"):
            read()
