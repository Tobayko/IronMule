"""Verify that the generated strategy, worker and independent MMVQ scope agree on a cohort."""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_moe_codegen import tree  # noqa: F401

from ironmule import evolution, ggml_binary, layout_codegen, moe_codegen, ttft_policy
from ironmule_product.ggml_bridge import _native_strategy
from lab.portable_gpu import mmvq_check, trial_worker


def _plan(*, dual=True):
    bits, short = (0, 1, 2), (0, 1, 4)
    layout = {"bits": list(bits), "short_bits": list(short), "parent": "1"*64, "routing": "2"*64,
              "sha256": layout_codegen.digest(bits, short_bits=short, dual=dual)}
    if dual:
        layout["dual"] = True
    return dict(ttft_policy.DEFAULT, layout=layout, packed=1, burst=1, stripe_map=[0, 0, 32],
                gather_map=[0]*8, cohort=7)


@pytest.mark.parametrize("prefix", [5, 6, 7, 8])
def test_stagger_plan_survives_exact_native_recovery(prefix, tree):  # noqa: F811
    plan = dict(_plan(), cohort=prefix)
    evolution.validate(plan)
    assert moe_codegen._plan(plan) == plan
    mmq = tree / moe_codegen.TARGET / "mmq.cu"
    stock = mmq.read_bytes()
    moe_codegen.patch(tree, plan)
    marker = mmq.read_bytes()
    assert moe_codegen._known_mmq(stock, marker)
    key = f'"cohort":{prefix}'.encode()
    assert key in marker
    assert not moe_codegen._known_mmq(stock, marker.replace(key, b'"cohort":9'))
    assert moe_codegen.patch(tree, None) == moe_codegen.PINS


def test_stagger_rejects_malformed_or_conflicting_modes():
    plan = _plan()
    invalid = [_plan(dual=False), *(dict(plan, cohort=v) for v in (None, True, 4, 9, 7., "7")),
               *({k: v for k, v in plan.items() if k != key}
                 for key in ("stripe_map", "layout", "gather_map", "rows", "triple")),
               *(dict(plan, **{k: v}) for k, v in (
                   ("lead", 3), ("short", 4), ("bins", 1), ("triple", 1), ("stripe", 8),
                   ("rows", 4), ("stripe_map", [0, 0, 0]), ("gather_map", [0]*7),
                   ("gather_map", [False]*8), ("gather", 2)))]
    for bad in invalid:
        with pytest.raises(ValueError):
            evolution.validate(bad)


def test_stagger_oracle_requires_exact_runtime_binding_and_retains_load_guard():
    plan = _plan()
    runtime = {"mmvq_oracle": mmvq_check.VERSION, "stagger_dispatch": "observed-split-v1",
               "stagger_prefix": 7}
    scope = {"strategy": plan, "runtime": runtime}
    assert mmvq_check.required(scope)
    for bad in ({k: v for k, v in runtime.items() if k != key} for key in runtime):
        with pytest.raises(ValueError):
            mmvq_check.required(dict(scope, runtime=bad))
    for bad in (dict(runtime, stagger_dispatch="observed-split-v2"),
                *(dict(runtime, stagger_prefix=v) for v in (True, 7., "7", 6, 8))):
        with pytest.raises(ValueError, match="stagger dispatch"):
            mmvq_check.required(dict(scope, runtime=bad))
    scope["strategy"] = dict(plan, stripe_map=[0, 16, 32])
    with pytest.raises(ValueError, match="load dispatch"):
        mmvq_check.required(scope)
    runtime["load_dispatch"] = "load-aware-v1"
    assert mmvq_check.required(scope)


def test_compiled_strategy_marker_rejects_stale_or_missing_worker_prefix(tmp_path, monkeypatch):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++ compiler")
    plan = _plan()
    library = tmp_path / "libggml-cuda.so"
    subprocess.run([compiler, "-x", "c++", "-", "-shared", "-fPIC", "-o", library],
                   input=moe_codegen._mmq(b"", plan), check=True, timeout=30)
    engine = SimpleNamespace(L=SimpleNamespace(_lib=ctypes.CDLL(str(library))), gpu_layers=1)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(library), None)])
    for field, env in trial_worker.STRATEGY_ENV.items():
        if field in plan:
            monkeypatch.setenv(env, str(plan[field]))
        else:
            monkeypatch.delenv(env, raising=False)
    key = "IRONMULE_MOE_COHORT"
    monkeypatch.setenv(key, "7")
    for prefix in (0, 7., 8):
        engine._moe_cohort = prefix
        with pytest.raises(ValueError, match="worker cohort"):
            _native_strategy(engine)
    engine._moe_cohort = 7
    assert _native_strategy(engine) == plan
    for value in ("6", "07", "8", None):
        if value is None:
            monkeypatch.delenv(key)
        else:
            monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match="flags differ"):
            _native_strategy(engine)
