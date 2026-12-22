"""CPU ABI fixtures and synthetic paired HTTP telemetry only."""
import copy
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_paired_watch import _generation, archive  # noqa: F401

from ironmule import ggml_binary, ttft_policy, wave_policy
from ironmule_product.ggml_bridge import GgmlBridge, _profile_mmq_counter
from lab.portable_gpu import paired_watch, profile_watch

PANEL = "7" * 64
PLAN = {"tile": 0, "triple": 0}


def test_mapped_counter_bound_to_header_and_panel(tmp_path, monkeypatch):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    path = tmp_path / "libggml-cuda.so"
    subprocess.run([compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)], check=True,
                   timeout=30, text=True, input=f"""
        #include <stdint.h>
        uint64_t count;
        int changed;
        uint64_t ironmule_profile_mmq_calls(void) {{ return count; }}
        const char *ironmule_profile_mmq_sha256(void) {{ return changed ? "" : "{profile_watch.HEADER}"; }}
    """)
    lib = ctypes.CDLL(str(path))
    count = ctypes.c_uint64.in_dll(lib, "count")
    changed = ctypes.c_int.in_dll(lib, "changed")
    prefill = {"calls": 4}
    engine = SimpleNamespace(L=SimpleNamespace(_lib=lib), gpu_layers=1, _argmax_only=object(),
                             summary=lambda: {"steps": {}, "speculation": None, "prefill_batch": prefill})
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", PANEL)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [])
    with pytest.raises(ValueError, match="unbound"):
        _profile_mmq_counter(engine, PLAN)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(path), None)])
    for plan in (None, {}, {"tile": 0}, dict(PLAN, triple=1), dict(PLAN, tile=True), dict(PLAN, layout={})):
        with pytest.raises(ValueError, match="unbound"):
            _profile_mmq_counter(engine, plan)
    monkeypatch.delenv("IRONMULE_PROFILE_MMQ")
    with pytest.raises(ValueError, match="unbound"):
        _profile_mmq_counter(engine, PLAN)
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", PANEL)
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._agent = engine, None
    bridge._profile_mmq_counter = _profile_mmq_counter(engine, PLAN)
    for value in (0, 2**35 + 1):
        count.value = value
        assert bridge.counters()["prefill_batch"] == {
            "calls": 4, "profile_mmq_calls": value, "profile_mmq_sha256": profile_watch.HEADER,
            "profile_mmq_panel": PANEL,
        }
        assert prefill == {"calls": 4}
    for value in (2**35, 2**63):
        count.value = value
        with pytest.raises(ValueError, match="counter"):
            bridge.counters()
    changed.value = 1
    with pytest.raises(ValueError, match="header"):
        bridge.counters()


def _trial(data, rates=((4, 2), (5, 1))):
    _generation(data)
    for identity in (data["scope"], data["champion"]):
        identity["hardware"] = {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "device_sha256": "a" * 64}
        identity["runtime"]["profile_mmq"] = {
            "version": profile_watch.VERSION, "header": profile_watch.HEADER, "build": profile_watch.BUILD,
            "panel": PANEL, "device": "a" * 64,
        }
    data["scope"]["strategy"] = dict(PLAN)
    for period, rate in zip(data["rounds"], rates, strict=True):
        for arm in period["arms"]:
            probe = arm["name"] == "B"
            if probe:
                arm["before"]["prefill"].update(profile_mmq_calls=123, profile_mmq_sha256=profile_watch.HEADER,
                                                 profile_mmq_panel=PANEL)
            state = copy.deepcopy(arm["before"])
            for section in ("copy_waves", "quality_waves"):
                for i, wave in enumerate(arm["result"][section]):
                    for row in wave["requests"]:
                        row["prompt_tokens"] = 149 if section == "copy_waves" else 31
                        row["total_tokens"] = row["prompt_tokens"] + row["completion_tokens"]
                        state["compact"] += row["completion_tokens"]
                        state["requests"]["completed"] += 1
                    if section == "quality_waves":
                        if probe:
                            state["prefill"]["profile_mmq_calls"] += 39 * rate[i]
                        if i == 0:
                            state["prefill"].update(calls=1, rows=62, prompts=2)
                    wave["worker"] = copy.deepcopy(state)
            arm["after"] = state
    return data


def test_replay_host_submission_deltas_in_both_orders(archive):  # noqa: F811
    assert profile_watch.verify(archive) == []
    data = _trial(archive)
    assert profile_watch.verify(data) == [[156, 78], [195, 39]]
    scope = data["scope"]
    profile_watch.snapshot({}, scope, "B", 0)
    with pytest.raises(ValueError, match="snapshot"):
        profile_watch.snapshot({}, scope, "B", 1)


def test_g1_no_strategy_or_markers(archive):  # noqa: F811
    scope = _trial(copy.deepcopy(archive))["champion"]
    g1 = _generation(archive, champion=False)
    g1["scope"]["hardware"] = scope["hardware"]
    g1["scope"]["runtime"] = scope["runtime"]
    assert profile_watch.verify(g1) == []
    assert paired_watch.judge(g1)["status"] == "passed"
    g1["rounds"][0]["arms"][1]["before"]["prefill"]["profile_mmq_calls"] = 0
    assert paired_watch.judge(g1)["status"] == "invalid"


@pytest.mark.parametrize(("key", "value"), [
    ("panel", profile_watch.PRIOR), ("panel", profile_watch.REPEAT), ("panel", profile_watch.THIRD), ("panel", "0" * 64), ("panel", 2), ("device", "b" * 64),
    ("version", "j8"), ("header", "2" * 64), ("build", "3" * 64), ("additional", 0),
])
def test_reject_swapped_receipt_even_if_both_scopes_modified(archive, key, value):  # noqa: F811
    data = _trial(archive)
    for scope in (data["scope"], data["champion"]):
        scope["runtime"]["profile_mmq"][key] = value
    with pytest.raises(ValueError):
        profile_watch.verify(data)


@pytest.mark.parametrize("error", [
    "counter", "header", "panel", "copy", "final", "leak", "order", "receipt", "strategy", "control",
    "shape", "typed", "compact", "quality", "missing", "parent", "layers", "fusion", "unmarked",
])
def test_invalid_activation_rejected(archive, error):  # noqa: F811
    data = _trial(archive)
    b, a, aa = data["rounds"][1]["arms"]
    wave = b["result"]["quality_waves"][0]
    state = wave["worker"]
    prefill = state["prefill"]
    if error == "counter":
        prefill["profile_mmq_calls"] = 0
    elif error == "header":
        prefill["profile_mmq_sha256"] = "0" * 64
    elif error == "panel":
        prefill.pop("profile_mmq_panel")
    elif error == "copy":
        b["result"]["copy_waves"][0]["worker"]["prefill"]["profile_mmq_calls"] += 39
    elif error == "final":
        b["after"]["requests"]["failed"] += 1
    elif error == "leak":
        aa["result"]["copy_waves"][0]["worker"]["prefill"]["profile_mmq_calls"] = 0
    elif error == "order":
        data["rounds"][0]["seed"] = b["result"]["seed"]
    elif error == "receipt":
        data["scope"]["runtime"].pop("profile_mmq")
    elif error == "strategy":
        data["scope"]["strategy"].pop("triple")
    elif error == "control":
        a["before"]["prefill"].update(prefill)
    elif error == "shape":
        prefill["rows"] = 60
    elif error == "typed":
        prefill["profile_mmq_calls"] = True
    elif error == "compact":
        state["compact"] -= 1
    elif error == "quality":
        wave["requests"][0]["correct"] = False
    elif error == "missing":
        wave.pop("worker")
    elif error == "parent":
        data["champion"] = None
    elif error == "layers":
        prefill["profile_mmq_calls"] += 1
    elif error == "fusion":
        data = _trial(archive, ((16, 1), (2, 1)))
    elif error == "unmarked":
        prefill.pop("profile_mmq_calls")
    with pytest.raises(ValueError):
        profile_watch.verify(data)
    assert not paired_watch.judge(data)["passed"]


@pytest.mark.parametrize("inactive", [None, 0, 1, 2, 3])
def test_complete_screen_replay_vetoes_any_inactive_wave(archive, inactive):  # noqa: F811
    rates = [[4, 2], [5, 1]]
    if inactive is not None:
        rates[inactive // 2][inactive % 2] = 0
    data = _trial(archive, rates)
    scope, champion = data["scope"], data["champion"]
    champion.update(shape=scope["shape"], generated_sha256=scope["generated_sha256"])
    for identity in (scope, champion):
        identity["runtime"]["wave_policy"] = wave_policy.VERSION
    screen = ttft_policy.start(champion, [], protocol=ttft_policy.POOLED)

    def sample(plan):
        scale = .94 if plan["stripe"] else 1.
        return {"digest": "9" * 64, "compact": 120, "fallback": 0, "bursts": 4 * plan["burst"],
                "triples": 0, "pairs": 42, "prefill": [10 * scale] * 10, "p95": [10 * scale] * 10,
                "first_ms": [[10 * scale] * n for n in (2, 2, 4, 4, 8, 8, 16, 16, 16, 16)],
                "elapsed": [35 * scale] * 10, "decode": [2 * scale] * 10}

    while (plan := ttft_policy.next_plan(screen)) is not None:
        screen["rows"].append({"plan": plan, "sample": sample(plan)})
    strategy = ttft_policy.winner(screen)
    assert strategy["triple"] == strategy["tile"] == 0
    data.update(screen=screen, confirmation=sample(strategy))
    scope["strategy"] = strategy
    for period in data["rounds"]:
        for arm in period["arms"]:
            if arm["name"] != "B":
                continue
            waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
            states = [arm["before"], *(w["worker"] for w in waves), arm["after"]]
            for i, state in enumerate(states):
                state["strategy"] = strategy
                waited = int(strategy["gather"] and i >= len(waves)-1)
                state["admission"] = {"limit_ms": strategy["gather"], "waits": waited, "joins": waited}
                for key, switch in (("moe_column_calls", "packed"), ("moe_ordered_steps", "ordered")):
                    if strategy[switch]:
                        state["prefill"][key] = state["prefill"]["calls"]
                if strategy["burst"]:
                    state["prefill"]["moe_bursts"] = int(i >= len(waves)-2)
    verdict = paired_watch.judge(data)
    if inactive is None:
        assert verdict["status"] == "passed", verdict
    else:
        assert verdict["status"] == "veto", verdict
        assert verdict["reasons"] == ["inactive MMQ profile dispatch in a mixed HTTP wave"]
