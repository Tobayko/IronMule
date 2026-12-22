"""CPU ABI fixtures and synthetic paired HTTP telemetry only."""
import copy
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_paired_watch import _generation, archive  # noqa: F401

from ironmule import arrival_policy, ggml_binary, ttft_policy, wave_policy
from ironmule_product.ggml_bridge import GgmlBridge, _profile_mmq_counter
from lab.portable_gpu import generation_history, paired_watch, profile_watch

PANEL = "7" * 64
PAIR = "8" * 64
PLAN = {"tile": 0, "triple": 0}


def test_mapped_counter_bound_to_header_and_panel(tmp_path, monkeypatch):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    path = tmp_path / "libggml-cuda.so"
    subprocess.run([compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)], check=True,
                   timeout=30, text=True, input=f"""
        #include <stdint.h>
        uint64_t count, copies;
        uint64_t ironmule_profile_pair_calls(void) {{ return copies; }}
        int changed;
        uint64_t ironmule_profile_mmq_calls(void) {{ return count; }}
        const char *ironmule_profile_mmq_sha256(void) {{ return changed ? "" : "{profile_watch.HEADER}"; }}
    """)
    lib = ctypes.CDLL(str(path))
    count = ctypes.c_uint64.in_dll(lib, "count")
    copies = ctypes.c_uint64.in_dll(lib, "copies")
    changed = ctypes.c_int.in_dll(lib, "changed")
    prefill = {"calls": 4}
    engine = SimpleNamespace(L=SimpleNamespace(_lib=lib), gpu_layers=1, _argmax_only=object(),
                             summary=lambda: {"steps": {}, "speculation": None, "prefill_batch": prefill})
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", PANEL)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", PAIR)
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
    monkeypatch.delenv("IRONMULE_PROFILE_PAIR")
    with pytest.raises(ValueError, match="unbound"):
        _profile_mmq_counter(engine, PLAN)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", PAIR)
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._agent = engine, None
    bridge._profile_mmq_counter = _profile_mmq_counter(engine, PLAN)
    for value in (0, 2**35 + 1):
        count.value = value
        copies.value = 2*value
        assert bridge.counters()["prefill_batch"] == {
            "calls": 4, "profile_mmq_calls": value, "profile_mmq_sha256": profile_watch.HEADER,
            "profile_mmq_panel": PANEL, "profile_pair_calls": 2*value, "profile_pair_panel": PAIR,
        }
        assert prefill == {"calls": 4}
    for value in (2**35, 2**63):
        count.value = value
        with pytest.raises(ValueError, match="counter"):
            bridge.counters()
    count.value = 2**35 + 1
    for value in (2**36, 2**63):
        copies.value = value
        with pytest.raises(ValueError, match="counter"):
            bridge.counters()
    changed.value = 1
    with pytest.raises(ValueError, match="header"):
        bridge.counters()


def _trial(data, rates=((4, 2), (5, 1)), *, silent=None, single=None):
    _generation(data)
    for identity in (data["scope"], data["champion"]):
        identity["hardware"] = {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "device_sha256": "a" * 64}
        identity["runtime"]["profile_pair"] = {"build": profile_watch.PAIR_BUILD, "panel": PAIR}
        identity["runtime"]["profile_mmq"] = {
            "version": profile_watch.VERSION, "header": profile_watch.HEADER, "build": profile_watch.BUILD,
            "panel": PANEL, "device": "a" * 64,
        }
    data["scope"]["strategy"] = dict(PLAN)
    for order, (period, rate) in enumerate(zip(data["rounds"], rates, strict=True)):
        for arm in period["arms"]:
            probe = arm["name"] == "B"
            if probe:
                arm["before"]["prefill"].update(profile_mmq_calls=123, profile_mmq_sha256=profile_watch.HEADER,
                                                 profile_mmq_panel=PANEL, profile_pair_panel=PAIR,
                                                 profile_pair_calls=211)
            state = copy.deepcopy(arm["before"])
            for section in ("copy_waves", "quality_waves"):
                for i, wave in enumerate(arm["result"][section]):
                    for row in wave["requests"]:
                        row["prompt_tokens"] = 149 if section == "copy_waves" else 31
                        row["total_tokens"] = row["prompt_tokens"] + row["completion_tokens"]
                        state["compact"] += row["completion_tokens"]
                        state["requests"]["completed"] += 1
                    pf = state["prefill"]
                    if section == "quality_waves":
                        if probe:
                            pf["profile_mmq_calls"] += 39 * rate[i]
                        pairs, tokens = int(i == 0), 62
                    else:
                        pairs, tokens = wave["width"] // 2, 298
                        if probe and single in ((order, i), (order, "all")):
                            pairs = 0
                        if probe and silent != (order, i):
                            pf["profile_pair_calls"] += 39 * pairs
                    pf["calls"] += pairs
                    pf["prompts"] += 2 * pairs
                    pf["rows"] += tokens * pairs
                    wave["worker"] = copy.deepcopy(state)
            arm["after"] = state
    return data


def test_replay_host_submission_deltas_in_both_orders(archive):  # noqa: F811
    assert profile_watch.verify(archive) == []
    data = _trial(archive)
    assert profile_watch.regroup_deltas(data) == []
    assert profile_watch.verify(data) == [[156, 78], [195, 39]]
    assert profile_watch.pair_deltas(data) == [[39 * n for n in (1, 1, 2, 2, 4, 4, 8, 8, 4, 4, 2, 2, 1, 1)]] * 2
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
    assert profile_watch.regroup_deltas(g1) == []
    assert paired_watch.judge(g1)["status"] == "passed"
    pf = g1["rounds"][0]["arms"][1]["before"]["prefill"]
    pf["profile_pair_regroups"] = 0
    with pytest.raises(ValueError, match="control"):
        profile_watch.regroup_deltas(g1)
    del pf["profile_pair_regroups"]
    g1["rounds"][0]["arms"][1]["before"]["prefill"]["profile_mmq_calls"] = 0
    assert paired_watch.judge(g1)["status"] == "invalid"


def _startup(data, *, parent=False):
    scope = data["champion" if parent else "scope"]
    scope["runtime"].update(wave_policy=wave_policy.VERSION, arrival_policy=arrival_policy.DRAIN)
    state = copy.deepcopy(data["rounds"][0]["arms"][0 if parent else 1]["before"])
    state["requests"]["completed"] = 2
    state["compact"] = 240
    state["prefill"].update(calls=1, prompts=2, rows=298)
    event = dict(capacity=16, depth=1, joined=0, limit_ms=0, waited_us=0, first_us=937, streamed=1,
                 drained=0, drain_gaps_us=[], scan_us=None, drain_us=None)
    state["arrivals"] = dict(version=arrival_policy.DRAIN, covered=2, groups=1, events=[event],
                             drain_checks=0, drained=0)
    if not parent:
        scope["strategy"] = state["strategy"] = dict(ttft_policy.DEFAULT, stripe=8)
        state["admission"] = dict(limit_ms=0, waits=0, joins=0)
        state["prefill"].update(profile_mmq_calls=78, profile_pair_calls=39)
    return state, scope


def test_paired_restart_and_parent_restore(archive):  # noqa: F811
    data = _trial(archive)
    state, scope = _startup(data)
    generation_history.check_canary(state, scope)
    # Startup totals may include earlier qualification, never assume a zero origin.
    state["prefill"]["profile_pair_calls"] += 39
    generation_history.check_canary(state, scope)
    parent, control = _startup(data, parent=True)
    generation_history.check_canary(parent, control)
    parent["prefill"]["profile_pair_calls"] = 39
    with pytest.raises(ValueError, match="control"):
        generation_history.check_canary(parent, control)


@pytest.mark.parametrize("damage", ["inactive", "partial", "wrong_rows", "split", "no_fifo", "wrong_panel"])
def test_paired_restart_fails_closed(archive, damage):  # noqa: F811
    state, scope = _startup(_trial(archive))
    if damage == "split":
        trace = state["arrivals"]
        row = dict(trace["events"][0], first_us=None, streamed=0)
        trace.update(groups=2, events=[row, row.copy()])
    elif damage == "no_fifo":
        del scope["runtime"]["arrival_policy"]
        del state["arrivals"]
    elif damage == "wrong_rows":
        state["prefill"]["rows"] = 296
    elif damage == "wrong_panel":
        state["prefill"]["profile_pair_panel"] = PANEL
    else:
        state["prefill"]["profile_pair_calls"] = 0 if damage == "inactive" else 38
    with pytest.raises(ValueError, match="startup|profile pair snapshot"):
        generation_history.check_canary(state, scope)


@pytest.mark.parametrize(("key", "value"), [
    ("panel", profile_watch.PRIOR), ("panel", profile_watch.REPEAT), ("panel", profile_watch.THIRD),
    ("panel", profile_watch.V24), ("panel", "0" * 64), ("panel", 2), ("device", "b" * 64),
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


def _screen(data, *, regroup=False):
    scope, champion = data["scope"], data["champion"]
    champion.update(shape=scope["shape"], generated_sha256=scope["generated_sha256"])
    for identity in (scope, champion):
        identity["runtime"]["wave_policy"] = wave_policy.VERSION
        if regroup:
            identity["runtime"]["arrival_policy"] = arrival_policy.DRAIN
    screen = ttft_policy.start(champion, [], protocol=ttft_policy.POOLED)

    def sample(plan):
        scale = .94 if plan["stripe"] else 1.
        if regroup and plan["burst"] and not plan["ordered"]:
            scale = .8
        from test_profile_latency import _waves

        panel = {"staggered": _waves()} if "profile_pair" in screen else {}
        return {**panel, "digest": "9" * 64, "compact": 120, "fallback": 0, "bursts": 4 * plan["burst"],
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
                    state["prefill"]["moe_bursts"] = int(i >= 5)
    return data


def _regroup_trial(fixture, counts=(2, 1)):
    """CPU fixtures for two eligible groups and a streamed 7+9 in opposite orders."""
    data = _screen(_trial(fixture), regroup=True)
    plan = data["scope"]["strategy"]
    assert plan["burst"] == 1 and plan["gather"] == plan["ordered"] == 0
    layouts = [
        ([31, 55, 27, 31, 55, 26, 31, 55, 35, 30, 55, 26, 31, 55, 30, 30], 6, 456),
        ([31, 55, 27, 31, 55, 26, 31, 55, 35, 31, 55, 26, 31, 55, 30, 31], 4, 344),
    ]
    for period, (lengths, pairs, rows), count in zip(data["rounds"], layouts, counts, strict=True):
        for arm in period["arms"]:
            candidate = arm["name"] == "B"
            copies = arm["result"]["copy_waves"]
            mixed, tail = arm["result"]["quality_waves"]
            for record, length in zip(mixed["requests"], lengths, strict=True):
                record.update(prompt_tokens=length, total_tokens=length + record["completion_tokens"])
            events = []
            for wave in (None, *copies, mixed, tail):
                state = wave["worker"] if wave else arm["before"]
                depth = wave["width"] if wave else 1
                groups = [(depth, 0, 0)]
                if candidate and wave is mixed:
                    groups = [(8, 0, 0), (8, 0, 0)] if pairs == 6 else [(1, 6, 9)]
                for depth, drained, streamed in groups:
                    gaps = [100 * (i+1) for i in range(drained)]
                    scan = 700 if candidate and depth < 16 else None
                    events.append(dict(depth=depth, capacity=16, joined=0, waited_us=0, limit_ms=0,
                                       streamed=streamed, first_us=gaps[0] if gaps else None,
                                       drain_gaps_us=gaps, drained=drained, scan_us=scan, drain_us=scan))
                state["arrivals"] = dict(version=arrival_policy.DRAIN, covered=state["requests"]["completed"],
                                         groups=len(events), events=copy.deepcopy(events[-16:]),
                                         drain_checks=sum(e["scan_us"] is not None for e in events),
                                         drained=sum(e["drained"] for e in events))
                if candidate:
                    pf = state["prefill"]
                    pf["profile_pair_regroups"] = 0
                    if wave is mixed or wave is tail:
                        pf["profile_pair_regroups"] = count
                        pf["calls"] += pairs - 1
                        pf["prompts"] += 2 * (pairs - 1)
                        pf["rows"] += rows - 62
            arm["after"] = copy.deepcopy(tail["worker"])
    return data


@pytest.mark.parametrize("counts", [(2, 1), (0, 0)])
def test_optional_regroups_replayed_without_activation_credit(archive, counts):  # noqa: F811
    data = _regroup_trial(archive, counts)
    assert profile_watch.regroup_deltas(data) == [[n, 0] for n in counts]
    assert profile_watch.verify(data) == [[156, 78], [195, 39]]
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "passed", verdict


@pytest.mark.parametrize("damage", [
    "warmup", "copy", "tail", "decrease", "final", "negative", "bool", "float", "missing", "extra",
    "width", "same_group", "initial_width", "history", "pairs", "uniform", "control",
])
def test_invalid_regroup_telemetry_rejected(archive, damage):  # noqa: F811
    data = _regroup_trial(archive)
    b, a, _ = data["rounds"][1]["arms"]
    lead, tail = b["result"]["quality_waves"]
    state = lead["worker"]
    key = "profile_pair_regroups"
    onward = (state, tail["worker"], b["after"])
    if damage == "warmup":
        b["before"]["prefill"][key] = 1
    elif damage == "copy":
        b["result"]["copy_waves"][0]["worker"]["prefill"][key] = 1
    elif damage in ("tail", "decrease"):
        for reading in onward[1:]:
            reading["prefill"][key] = 2 if damage == "tail" else 0
    elif damage == "final":
        b["after"]["prefill"][key] = 2
    elif damage in ("negative", "bool", "float", "width", "same_group"):
        for reading in onward:
            reading["prefill"][key] = {"negative": -1, "bool": True, "float": 1., "width": 3, "same_group": 2}[damage]
    elif damage == "missing":
        del state["prefill"][key]
    elif damage == "extra":
        state["prefill"][key + "_alias"] = 1
    elif damage == "initial_width":
        state["arrivals"]["events"][-1].update(depth=3, streamed=7)
    elif damage == "history":
        state["arrivals"]["events"][-2]["scan_us"] -= 1
    elif damage in ("pairs", "uniform"):
        before = b["result"]["copy_waves"][-1]["worker"]["prefill"]
        calls = 0 if damage == "pairs" else 4
        if damage == "uniform":
            # Four pairs are possible but a uniform prefix cannot trigger a mixed deferral.
            for record in lead["requests"]:
                record.update(prompt_tokens=31, total_tokens=31 + record["completion_tokens"])
        for reading in onward:
            reading["prefill"].update(calls=before["calls"] + calls, prompts=before["prompts"] + 2*calls,
                                       rows=before["rows"] + 62*calls)
    elif damage == "control":
        a["before"]["prefill"][key] = 0
    reason = {"same_group": "regroup admission", "width": "regroup count", "pairs": "regroup count",
              "uniform": "regroup admission", "initial_width": "regroup admission"}.get(damage)
    with pytest.raises(ValueError, match=reason):
        profile_watch.regroup_deltas(data)
    assert paired_watch.judge(data)["status"] == "invalid"


@pytest.mark.parametrize(("switch", "value"), [
    ("burst", 0), ("burst", True), ("gather", 2), ("gather", False), ("ordered", 1), ("ordered", 0.),
    ("burst", None), ("gather", None), ("ordered", None),
])
def test_counter_only_on_exact_regroup_plan(archive, switch, value):  # noqa: F811
    data = _regroup_trial(archive)
    strategy = data["scope"]["strategy"]
    if value is None:
        del strategy[switch]
    else:
        strategy[switch] = value
    with pytest.raises(ValueError, match="snapshot"):
        profile_watch.regroup_deltas(data)


def test_no_regroup_credit_during_restart(archive):  # noqa: F811
    state, scope = _startup(_trial(archive))
    scope["strategy"]["burst"] = 1
    state["prefill"].update(profile_pair_regroups=0, moe_bursts=0)
    state["arrivals"].update(drain_checks=1)
    state["arrivals"]["events"][0].update(scan_us=10, drain_us=20)
    generation_history.check_canary(state, scope)
    state["prefill"]["profile_pair_regroups"] = 1
    with pytest.raises(ValueError, match="regroup during startup"):
        generation_history.check_canary(state, scope)


@pytest.mark.parametrize("inactive", [None, 0, 1, 2, 3])
def test_complete_screen_replay_vetoes_any_inactive_wave(archive, inactive):  # noqa: F811
    rates = [[4, 2], [5, 1]]
    if inactive is not None:
        rates[inactive // 2][inactive % 2] = 0
    verdict = paired_watch.judge(_screen(_trial(archive, rates)))
    if inactive is None:
        assert verdict["status"] == "passed", verdict
    else:
        assert verdict["status"] == "veto", verdict
        assert verdict["reasons"] == ["inactive MMQ profile dispatch in a mixed HTTP wave"]


@pytest.mark.parametrize("location", [(0, 0), (0, 7), (1, 3), (1, 13)])
def test_missing_pair_dispatch_vetoes_only_if_eligible(archive, location):  # noqa: F811
    data = _trial(archive, silent=location)
    assert profile_watch.inspect(data).inactive_pair
    verdict = paired_watch.judge(_screen(data))
    assert verdict["status"] == "veto", verdict
    assert verdict["reasons"] == ["inactive MMQ profile dispatch in a paired HTTP wave"]


def test_two_singletons_cannot_activate_pair_or_hide_missing_coverage(archive):  # noqa: F811
    data = _trial(copy.deepcopy(archive), single=(0, 0))
    assert not profile_watch.inspect(data).inactive_pair
    assert profile_watch.pair_deltas(data)[0][0] == 0
    assert paired_watch.judge(_screen(data))["status"] == "passed"
    first = data["rounds"][0]["arms"][1]["result"]["copy_waves"][0]["worker"]
    first["prefill"]["profile_pair_calls"] += 39
    with pytest.raises(ValueError, match="pair count"):
        profile_watch.verify(data)
    for order in (0, 1):
        assert profile_watch.inspect(_trial(copy.deepcopy(archive), single=(order, "all"))).inactive_pair


@pytest.mark.parametrize("damage", [
    "removed", "parent", "same", "stale", "extra", "build", "digest", "changed", "header",
    "bool", "missing", "negative", "excess", "layers", "cross", "control", "legacy", "unknown",
])
def test_reject_swapped_pair_evidence(archive, damage):  # noqa: F811
    data = _trial(archive)
    child, parent = data["scope"]["runtime"], data["champion"]["runtime"]
    b, a, _ = data["rounds"][1]["arms"]
    pf = b["result"]["copy_waves"][0]["worker"]["prefill"]
    if damage == "removed":
        del child["profile_pair"]
    elif damage == "parent":
        del parent["profile_pair"]
    elif damage in ("same", "stale", "extra", "build", "digest", "changed"):
        for runtime in (child, parent):
            runtime["profile_pair"].update({
                "same": {"panel": PANEL}, "stale": {"panel": profile_watch.V24}, "extra": {"x": 1},
                "build": {"build": profile_watch.BUILD}, "digest": {"panel": None}, "changed": {"panel": "6"*64},
            }[damage])
    elif damage == "header":
        pf["profile_mmq_sha256"] = profile_watch.V24_HEADER
    elif damage == "bool":
        pf["profile_pair_calls"] = True
    elif damage == "missing":
        del pf["profile_pair_panel"]
    elif damage == "negative":
        pf["profile_pair_calls"] -= 78
    elif damage == "excess":
        pf["profile_pair_calls"] += 39
    elif damage == "layers":
        pf["profile_pair_calls"] -= 1
    elif damage == "cross":
        b["result"]["quality_waves"][0]["worker"]["prefill"]["profile_pair_calls"] += 39
    elif damage == "control":
        a["result"]["copy_waves"][0]["worker"]["prefill"]["profile_pair_calls"] = 0
    elif damage == "legacy":
        for runtime in (child, parent):
            runtime["profile_mmq"].update(version="j8-fixed-depth-v1", header=profile_watch.V24_HEADER,
                                           panel=profile_watch.V24)
    elif damage == "unknown":
        pf["profile_pair_shadow"] = 0
    with pytest.raises(ValueError):
        profile_watch.verify(data)
    assert paired_watch.judge(data)["status"] == "invalid"


def test_legacy_replay_has_no_pair_receipt_or_pair_credit(archive):  # noqa: F811
    data = _trial(archive)
    for identity in (data["scope"], data["champion"]):
        runtime = identity["runtime"]
        del runtime["profile_pair"]
        runtime["profile_mmq"].update(version="j8-fixed-depth-v1", header=profile_watch.V24_HEADER,
                                      panel=profile_watch.V24)
    for period in data["rounds"]:
        b, = (arm for arm in period["arms"] if arm["name"] == "B")
        waves = b["result"]["copy_waves"] + b["result"]["quality_waves"]
        for state in (b["before"], b["after"], *(w["worker"] for w in waves)):
            del state["prefill"]["profile_pair_panel"], state["prefill"]["profile_pair_calls"]
            state["prefill"].update(profile_mmq_sha256=profile_watch.V24_HEADER, profile_mmq_panel=profile_watch.V24)
    assert profile_watch.inspect(data) == ([[156, 78], [195, 39]], [], False)
    data["scope"]["strategy"].update(burst=1, ordered=0, gather=0)
    assert profile_watch.regroup_deltas(data) == []
    b["before"]["prefill"]["profile_pair_regroups"] = 0
    with pytest.raises(ValueError, match="snapshot"):
        profile_watch.regroup_deltas(data)
    del b["before"]["prefill"]["profile_pair_regroups"]
    assert paired_watch.judge(_screen(data))["status"] == "passed"
    data["scope"]["runtime"]["profile_mmq"]["panel"] = PANEL
    with pytest.raises(ValueError, match="historical"):
        profile_watch.verify(data)
