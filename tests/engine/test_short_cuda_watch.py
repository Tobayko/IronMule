"""CPU linkage and synthetic HTTP replay for the independent CUDA J8 counter."""

import copy
import ctypes
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_mixed_watch import _lead_trial
from test_paired_watch import archive  # noqa: F401

from ironmule import evolution, ggml_binary, layout_codegen, layout_policy, ttft_policy
from ironmule_product import ggml_bridge
from lab.portable_gpu import (
    generation_build,
    generation_history,
    layout_check,
    mmvq_check,
    paired_watch,
    wave_watch,
)


def _dual(layout):
    short_bits = (0, 1, 3)
    return dict(layout, short_bits=list(short_bits), sha256=layout_codegen.digest(tuple(layout["bits"]),
                                                                                 short_bits=short_bits))


def _candidate(period):
    return next(arm for arm in period["arms"] if arm["name"] == "B")


@pytest.fixture
def trial(archive, monkeypatch):  # noqa: F811
    data = _lead_trial(archive)
    plan = data["scope"]["strategy"]
    plan["layout"] = _dual(plan["layout"])
    for scope in (data["scope"], data["champion"]):
        scope["runtime"]["mixed_cuda"] = layout_policy.SHORT_CUDA
    for period in data["rounds"]:
        arm = _candidate(period)
        result = arm["result"]
        origin = 117
        for state in [arm["before"], *(w["worker"] for w in result["copy_waves"])]:
            state["strategy"] = plan
            state["prefill"].update(short_mmq_start=origin, short_mmq_calls=origin)
        launches = origin
        for wave, batches in zip(result["quality_waves"], (9, 2), strict=True):
            launches += 39 * batches
            wave["worker"]["strategy"] = plan
            wave["worker"]["prefill"].update(short_mmq_start=origin, short_mmq_calls=launches)
        arm["after"] = copy.deepcopy(result["quality_waves"][-1]["worker"])
    # Keep the HTTP replay independent of the separately tested compiler and device probes.
    data.update(layout_test={}, screen={"rows": [{"sample": {}}], "screen_binary": {"libggml-cuda.so": "1" * 64}},
                confirmation={})
    for module, name in ((evolution, "validate_screen"), (evolution, "check_sample"),
                         (ttft_policy, "check_dispatch"), (layout_policy, "execution"),
                         (layout_check, "check_receipt"), (mmvq_check, "check_receipt")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    return data


@pytest.mark.parametrize("inactive", [None, 0, 1])
def test_each_quality_wave_requires_short_device_dispatch(trial, inactive):
    arm = _candidate(trial["rounds"][0])
    if inactive is not None:
        waves = arm["result"]["quality_waves"]
        skipped = (9, 2)[inactive] * 39
        for wave in waves[inactive:]:
            wave["worker"]["prefill"]["short_mmq_calls"] -= skipped
            wave["worker"]["prefill"]["layout_calls"] += skipped
        arm["after"] = copy.deepcopy(waves[-1]["worker"])
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("passed" if inactive is None else "veto"), verdict["reasons"]
    assert verdict["reasons"] == ([] if inactive is None else ["A,B,AA: inactive short MMQ dispatch"])
    assert all(set(order) == {"missed", "unmatched_waits"} for order in verdict["observation"]["pairing"]["orders"])


@pytest.mark.parametrize("fault", ["legacy", "missing layout", "version", "warmup", "copy", "origin", "missing count",
                                   "bool", "decrease", "undershoot", "excess", "control"])
def test_short_launches_require_bound_plan_and_feasible_wave_coverage(trial, fault):
    arm = _candidate(trial["rounds"][0])
    waves = arm["result"]["quality_waves"]
    prefill = waves[0]["worker"]["prefill"]
    if fault == "legacy":
        del trial["scope"]["runtime"]["mixed_cuda"]
    elif fault == "missing layout":
        del trial["scope"]["strategy"]["layout"]["short_bits"]
    elif fault == "version":
        trial["scope"]["runtime"]["mixed_cuda"] = "unknown"
    elif fault == "warmup":
        arm["before"]["prefill"]["short_mmq_calls"] += 1
    elif fault == "copy":
        arm["result"]["copy_waves"][-1]["worker"]["prefill"]["short_mmq_calls"] += 39
    elif fault == "origin":
        prefill["short_mmq_start"] += 1
    elif fault == "missing count":
        del prefill["short_mmq_calls"]
    elif fault == "bool":
        prefill["short_mmq_calls"] = True
    elif fault == "decrease":
        waves[1]["worker"]["prefill"]["short_mmq_calls"] = prefill["short_mmq_calls"] - 1
    elif fault == "undershoot":
        prefill["short_mmq_calls"] -= 1
    elif fault == "excess":
        prefill["short_mmq_calls"] = prefill["short_mmq_start"] + 9 * 40 + 1
    else:
        trial["rounds"][0]["arms"][0]["before"]["prefill"]["short_mmq_start"] = 0
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert "records" not in verdict


def test_short_group_eligibility_uses_native_batch_tokens():
    assert wave_watch._group_shapes([32] * 4 + [55] * 3, 2, 1, 293, short=4, quads=1,
                                    track_short=True) == {1}
    assert wave_watch._group_shapes([33] * 4 + [55] * 3, 2, 1, 297, short=4, quads=1,
                                    track_short=True) == {0}


def test_copy_canary_accepts_nonzero_origin_but_requires_zero_short_launches(trial):
    scope = trial["scope"]
    arm = _candidate(trial["rounds"][0])
    cold = copy.deepcopy(arm["before"])
    cold["requests"]["completed"] = 0
    cold["arrivals"].update(covered=0, groups=0, events=[])
    cold["prefill"] = None
    paired_watch.check_worker(cold, scope, "B", 0)
    pair = copy.deepcopy(arm["result"]["copy_waves"][0]["worker"])
    pair["requests"]["completed"] = 2
    pair["arrivals"].update(covered=2, groups=1, events=pair["arrivals"]["events"][-1:])
    generation_history.check_pair(pair, scope)
    pair["prefill"]["short_mmq_calls"] += 39
    with pytest.raises(ValueError, match="short MMQ during copy canary"):
        generation_history.check_pair(pair, scope)


def _link(path, code):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("requires a local C compiler")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([cc, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)],
                   input=code, text=True, timeout=30, check=True)


def _native_c(plan, *, short=True):
    source = f'''
    long long ordinary = 78, short_count = 117;
    int bad_digest = 0;
    const char *ironmule_layout_sha256(void) {{
        return bad_digest ? "invalid" : "{plan['layout']['sha256']}";
    }}
    long long ironmule_layout_calls(void) {{ return ordinary; }}
    '''
    if short:
        source += "long long ironmule_short_mmq_calls(void) { return short_count; }"
    return source


def test_bridge_reads_two_independent_absolute_counters_from_mapped_image(tmp_path, monkeypatch):
    layout = _dual({"bits": [0, 1, 2], "parent": "a" * 64, "routing": "b" * 64})
    plan = dict(ttft_policy.DEFAULT, layout=layout)
    path = tmp_path / "libggml-cuda.so"
    _link(path, _native_c(plan))
    loaded = ctypes.CDLL(str(path))
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *a, **k: [(k["only"], str(path), None)])
    bridge = ggml_bridge.GgmlBridge.__new__(ggml_bridge.GgmlBridge)
    prefill = {"calls": 2}
    bridge._engine = SimpleNamespace(gpu_layers=1, L=SimpleNamespace(_lib=loaded), summary=lambda: {
        "steps": {}, "speculation": None, "prefill_batch": prefill})
    bridge._agent = None
    bridge._layout_counter = ggml_bridge._layout_counter(bridge._engine, plan)
    bridge._short_counter = ggml_bridge._short_counter(bridge._engine, plan)
    bridge._layout_start = bridge._layout_counter()
    bridge._short_mmq_start = bridge._short_counter()
    short_count = ctypes.c_longlong.in_dll(loaded, "short_count")
    short_count.value = 2**35 + 39
    assert bridge.counters()["prefill_batch"] == dict(prefill, layout_start=78, layout_calls=78,
                                                      short_mmq_start=117, short_mmq_calls=short_count.value)
    assert prefill == {"calls": 2}
    bad_digest = ctypes.c_int.in_dll(loaded, "bad_digest")
    bad_digest.value = 1
    with pytest.raises(ValueError, match="short MMQ digest"):
        bridge._short_counter()
    bad_digest.value = 0
    short_count.value -= 39
    with pytest.raises(ValueError, match="decreasing CUDA short MMQ"):
        bridge._short_counter()
    with pytest.raises(ValueError, match="unexpected CUDA short MMQ"):
        ggml_bridge._short_counter(bridge._engine, None)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *a, **k: [])
    with pytest.raises(ValueError, match="missing mapped CUDA short MMQ"):
        ggml_bridge._short_counter(bridge._engine, plan)


@pytest.mark.parametrize("screen", [False, True])
def test_built_images_require_short_export_only_for_dual_layout(tmp_path, screen):
    layout = _dual({"bits": [0, 1, 2]})
    plan = {"layout": layout}
    path = tmp_path / "bin" / "libggml-cuda.so"
    if screen:
        marker = '''
        int ironmule_width_stripe(int n) { return n; }
        int ironmule_striped_calls(void) { return 1; }
        const char *ironmule_mmvq_policy(void) { return "ironmule.columns.v1=\\\"screen\\\""; }
        '''
    else:
        payload = json.dumps(plan, sort_keys=True, separators=(",", ":"))
        marker = f"const char *ironmule_strategy_json(void) {{ return {json.dumps(payload)}; }}"
    expected_plan = "screen" if screen else plan
    _link(path, _native_c(plan, short=False) + marker)
    with pytest.raises(ValueError, match="exports"):
        generation_build.strategy_exports(tmp_path, expected_plan, layout)
    _link(path, _native_c(plan) + marker)
    assert "ironmule_short_mmq_calls" in generation_build.strategy_exports(tmp_path, expected_plan, layout)
    with pytest.raises(ValueError, match="exports"):
        generation_build.strategy_exports(tmp_path, expected_plan, {"sha256": layout["sha256"]})
