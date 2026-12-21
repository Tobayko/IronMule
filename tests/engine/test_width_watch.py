"""Synthetic HTTP archives and a CPU shared-object stand-in for the private probe."""
import copy
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_paired_watch import _generation, archive  # noqa: F401

from ironmule import ggml_binary
from ironmule_product.ggml_bridge import GgmlBridge, _width8_counter
from lab.portable_gpu import width_watch


def test_observe_only_live_private_counter(tmp_path, monkeypatch):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    path = tmp_path / "libggml-cuda.so"
    subprocess.run([compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)], check=True,
                   timeout=30, text=True, input="""
        #include <stdint.h>
        uint64_t count;
        uint64_t ironmule_width8_calls(void) { return count; }
    """)
    lib = ctypes.CDLL(str(path))
    count = ctypes.c_uint64.in_dll(lib, "count")
    plan = {"graph": 1}
    prefill = {"calls": 4}
    engine = SimpleNamespace(L=SimpleNamespace(_lib=lib), gpu_layers=1, _argmax_only=object(),
                             summary=lambda: {"steps": {}, "speculation": None, "prefill_batch": prefill})
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL", raising=False)
    assert _width8_counter(engine, plan) is None
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [])
    with pytest.raises(ValueError, match="unbound"):
        _width8_counter(engine, plan)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(path), None)])
    with pytest.raises(ValueError, match="unbound"):
        _width8_counter(engine, None)
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._agent = engine, None
    bridge._width8_counter = _width8_counter(engine, plan)
    for value in (0, 2**35 + 1):
        count.value = value
        assert bridge.counters()["prefill_batch"] == {"calls": 4, "width8_calls": value}
        assert prefill == {"calls": 4}
    for value in (2**35, 2**63):
        count.value = value
        with pytest.raises(ValueError, match="width8 CUDA counter"):
            bridge.counters()


def _trial(data, rates=(1, 2)):
    _generation(data)
    data["scope"]["runtime"]["width8"] = width_watch.VERSION
    data["scope"]["strategy"] = {"graph": 1}
    for period, rate in zip(data["rounds"], rates, strict=True):
        for arm in period["arms"]:
            probe = arm["name"] == "B"
            arm["before"]["compact"] = 80
            if probe:
                arm["before"]["prefill"]["width8_calls"] = 9
            state = copy.deepcopy(arm["before"])
            for section in ("copy_waves", "quality_waves"):
                for wave in arm["result"][section]:
                    state["compact"] += sum(row["completion_tokens"] for row in wave["requests"])
                    if probe:
                        if wave["width"] == 8:
                            state["prefill"]["width8_calls"] += rate
                        elif wave["width"] == 16:
                            state["prefill"]["width8_calls"] += 1
                    wave["worker"] = copy.deepcopy(state)
            arm["after"] = state
    return data


def test_credit_only_timed_eight_stream_copy_in_both_orders(archive):  # noqa: F811
    assert width_watch.verify(archive) == []
    assert width_watch.verify(_trial(archive)) == [4, 8]


def test_legacy_and_parent_trials_never_receive_activation_credit(archive):  # noqa: F811
    for runtime in ("legacy", None, {"width8": width_watch.VERSION}):
        if runtime is None:
            del archive["scope"]["runtime"]
        else:
            archive["scope"]["runtime"] = runtime
        assert width_watch.verify(archive) == []
    archive["rounds"][0]["arms"][1]["before"]["prefill"] = {"width8_calls": 0}
    with pytest.raises(ValueError, match="unexpected width8"):
        width_watch.verify(archive)


@pytest.mark.parametrize("rates", [(0, 1), (1, 0), (1, 3)])
def test_no_credit_for_warmup_wider_or_quality_calls(archive, rates):  # noqa: F811
    with pytest.raises(ValueError, match="width8 dispatch"):
        width_watch.verify(_trial(archive, rates))


@pytest.mark.parametrize("issue", ["control", "mid_control", "missing", "bool", "negative", "overflow",
                                  "regression", "small", "end", "compact", "fallback", "no_plan",
                                  "no_champion", "unmarked", "unknown", "wrong_order", "fake_width"])
def test_reject_leaks_or_corrupted_snapshots(archive, issue):  # noqa: F811
    data = _trial(archive)
    candidate, _, control = data["rounds"][1]["arms"]
    wave = candidate["result"]["copy_waves"][2]
    invalid = {"bool": True, "negative": -1, "overflow": 2**63, "regression": 8, "small": 10}
    if issue in invalid:
        wave["worker"]["prefill"]["width8_calls"] = invalid[issue]
    elif issue == "control":
        control["before"]["prefill"]["width8_calls"] = 0
    elif issue == "mid_control":
        control["result"]["quality_waves"][0]["worker"]["prefill"]["width8_calls"] = 3
    elif issue == "missing":
        del wave["worker"]["prefill"]["width8_calls"]
    elif issue == "end":
        candidate["after"]["prefill"]["width8_calls"] += 1
    elif issue in ("compact", "fallback"):
        wave["worker"][issue] += 1
    elif issue == "no_plan":
        del data["scope"]["strategy"]
    elif issue == "no_champion":
        data["champion"] = None
    elif issue == "unmarked":
        del data["scope"]["runtime"]["width8"]
    elif issue == "unknown":
        data["scope"]["runtime"]["width8"] = "other"
    elif issue == "wrong_order":
        data["rounds"].reverse()
    elif issue == "fake_width":
        wave["width"] = 8
    with pytest.raises(ValueError):
        width_watch.verify(data)
