"""Exercise generated MMQ integration. Timings and worker counters here are fixtures."""
import copy
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_generation_history import _comparison
from test_layout_codegen import original, tree  # noqa: F401
from test_layout_lab import _forward, _labels, _periods
from test_layout_micro import _readings
from test_paired_watch import archive  # noqa: F401
from test_ttft_policy import _per_request

from ironmule import (
    dream,
    evolution,
    layout_codegen,
    layout_policy,
    moe_codegen,
    reduction_policy,
    ttft_policy,
)
from ironmule._experience_store import DB, sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    cuda_dream,
    generation_build,
    generations,
    layout_check,
    layout_lab,
    layout_oracle,
    paired_watch,
    reduction_build,
    reduction_session,
    strategy_search,
)
from lab.portable_gpu import (
    generation_history as journal,
)


def routes():
    def trace(n):
        counts = [2384 // n + (i < 2384 % n) if i < n else 0 for i in range(256)]
        return [8, _labels(_forward(counts))]

    return {"train": [trace(42)], "holdout": [trace(n) for n in (16, 64, 256)]}


def test_reject_missing_duplicate_or_impossible_route_evidence(tmp_path):
    args = SimpleNamespace(layout_traces=tmp_path / "routes.json")
    bad = routes()
    bad["train"][0][1][-1] = 1
    for invalid in ("null", '{"train": [], "train": []}', json.dumps(bad)):
        args.layout_traces.write_text(invalid)
        with pytest.raises(ValueError):
            generations._routes(args, None, None, None)
    args.layout_traces.write_text(json.dumps(routes()))
    assert generations._routes(args, None, None, None) == routes()


def test_build_restores_both_specializations_and_excludes_competing_builds(tree, monkeypatch):  # noqa: F811
    for name in moe_codegen.PINS:
        source = Path(os.environ["IRONMULE_TEST_MODERN_LLAMA_SOURCE"]) / moe_codegen.TARGET / name
        (tree / moe_codegen.TARGET / name).write_bytes(source.read_bytes())
    layout = layout_policy.select(routes(), "a"*64)
    plan = dict(ttft_policy.DEFAULT, stripe=8, layout=layout)
    unit = tree / layout_codegen.TARGET
    edited = [unit, *(tree / moe_codegen.TARGET / name for name in moe_codegen.PINS)]
    stock = [p.read_bytes() for p in edited]
    args = tree, tree / "output", [256, 32], 2, tree / "log"
    for variant in ("screen", plan):
        def interrupted(*_, variant=variant):
            assert all(p.read_bytes() != old for p, old in zip(edited, stock, strict=True))
            assert layout["sha256"].encode() in unit.read_bytes()
            assert (layout["parent"].encode() in edited[1].read_bytes()) == (variant == plan)
            with pytest.raises(BlockingIOError):
                strategy_search.build(*args)
            raise subprocess.TimeoutExpired("cmake", 10)

        monkeypatch.setattr(reduction_build, "build", interrupted)
        with pytest.raises(subprocess.TimeoutExpired):
            strategy_search.build(*args, plan=variant, screen_layout=layout if variant == "screen" else None)
        assert [p.read_bytes() for p in edited] == stock
        assert not (unit.parent / "ironmule-q4").exists()
        assert not (unit.parent / ".ironmule-q4.binding").exists()


def _telemetry(state, plan):
    state["strategy"] = plan
    state["admission"] = {"limit_ms": 0, "waits": 0, "joins": 0}
    prefill = state["prefill"]
    prefill.update(layout_start=10, layout_calls=11 + prefill["calls"]*39)
    if plan["burst"]:
        prefill["moe_bursts"] = int(prefill["calls"] > 1)
    for switch, field in (("packed", "moe_column_calls"), ("ordered", "moe_ordered_steps")):
        if plan[switch]:
            prefill[field] = prefill["calls"]


def _dispatch(plan, frozen):
    calls = [39, 39, 78, 78, 156, 156, 312, 312, 0, 39] if "layout" in plan else None
    return {"header": plan.get("layout", {}).get("sha256"), "calls": calls,
            "native": {tag: frozen[name] for tag, name in paired_watch.NATIVE.items()}}


def _screen(args, h, monkeypatch, binary):
    images = {**binary, "libggml-cuda.so": "e"*64}
    frozen = []
    builds = []
    controls = []

    def probe(args, folder, plan, label, *, frozen):
        sample = _per_request(plan)
        if "layout" in plan:
            assert frozen == (binary if label == "confirmation" else images)
        else:
            controls.append(label)
            assert frozen == h.champion["binary"]
        sample["execution"] = _dispatch(plan, frozen)
        return sample

    monkeypatch.setattr(cuda_dream, "_binary", lambda _: images)
    monkeypatch.setattr(generation_build, "freeze", lambda *a: frozen.append(a[-1]))
    monkeypatch.setattr(strategy_search, "_probe", probe)
    monkeypatch.setattr(strategy_search, "build", lambda *a, **kw: builds.append(kw))
    screen = strategy_search.search(args, args.state, h)
    assert controls == ["screen-0", f"screen-{len(screen['rows'])-3}"]
    assert frozen == [images] and builds == [{"plan": "screen", "screen_layout": screen["layout"]}]
    plan = evolution.winner(screen)
    assert plan["layout"]["parent"] == h.state.active
    assert not plan["triple"] and not plan["gather"] and not plan["tile"]
    with pytest.raises(ValueError, match="screen image"):
        strategy_search.confirm(args, args.state, plan, screen)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: binary)
    return screen, strategy_search.confirm(args, args.state, plan, screen)


def _isolated(memory, base, h, monkeypatch):
    # Substitute just the device boundary. All dispatch and numerical checks still run.
    def device(work, tables, headers, candidate, workers, enabled, bits, *, instrumented):
        assert enabled and instrumented and b"ironmule_layout_calls()" in workers["candidate"]
        assert sha(candidate) == layout_codegen.digest(bits)
        host = layout_oracle.expected(tables).astype("<f4")
        output = np.empty_like(host)
        for i in range(3):
            output[i, (37*np.arange(2384) + 97*i) % 2384] = host[i]
        blobs = {"host.f32": host.tobytes(), "device.f32": output.tobytes()}
        periods = _periods()
        for period in periods:
            for arm in period:
                arm["outputs"] = {k: sha(v) for k, v in blobs.items()}
                if arm["name"] == "B":
                    arm["layout_counts"] = _readings()
                    for timing in arm["timings"]:
                        timing["launch"][0] = 8*((405+3)//4)*4
        build = {"nvcc": "12.8.93", "binaries": {"stock": "a"*64, "candidate": "b"*64}}
        return {"hardware": base["hardware"], "build": build, "periods": periods}, blobs

    monkeypatch.setattr(layout_lab, "_experiment", device)
    path = Path(os.environ["IRONMULE_TEST_MODERN_LLAMA_SOURCE"])
    args = memory, path, base, h.state.active, routes()
    result = layout_check.require(*args)
    monkeypatch.setattr(layout_lab, "_experiment", lambda *a, **kw: pytest.fail("duplicate device experiment"))
    assert layout_check.require(*args) == result
    return result


def _invalid_trials(data):
    for mutate in ("control", "screen", "confirmation", "digest", "counter", "reset", "unused", "routes",
                   "missing", "device", "capture", "grid", "outputs", "flags", "one_wave", "host", "failed"):
        bad = copy.deepcopy(data)
        screen = bad["screen"]
        arm = next(a for a in bad["rounds"][1]["arms"] if a["name"] == "B")
        before, after = (arm[k]["prefill"] for k in ("before", "after"))
        if mutate == "control":
            screen["rows"][-3]["sample"]["execution"]["native"]["backend/CUDA"] = screen["screen_binary"]["libggml-cuda.so"]
        elif mutate == "screen":
            screen["rows"][-1]["sample"]["execution"]["calls"] = True
        elif mutate == "confirmation":
            bad["confirmation"]["execution"]["native"]["backend/CUDA"] = screen["screen_binary"]["libggml-cuda.so"]
        elif mutate == "digest":
            bad["confirmation"]["execution"]["header"] = "d"*64
        elif mutate == "counter":
            after["layout_calls"] = before["layout_calls"]
        elif mutate == "reset":
            after["layout_start"] -= 1
        elif mutate == "unused":
            del after["layout_calls"]
        elif mutate == "flags":
            bad["layout_test"]["inputs"]["flags"].remove("-use_fast_math")
        elif mutate == "host":
            bad["confirmation"]["execution"]["native"]["llama_backend_init"] = "f"*64
        elif mutate == "failed":
            del screen["rows"][2]["sample"]
            screen["rows"][2]["error"] = "RuntimeError"
        elif mutate == "one_wave":
            calls = bad["confirmation"]["execution"]["calls"]
            calls[7] -= 1
            calls[-1] += 1
        elif mutate == "missing":
            del bad["layout_test"]
        elif mutate == "device":
            bad["layout_test"]["measurements"]["hardware"] = dict(bad["scope"]["hardware"], gpu="different")
        elif mutate == "capture":
            bad["layout_test"]["measurements"]["periods"][1][0]["layout_counts"][1][2] += 1
        elif mutate == "grid":
            bad["layout_test"]["measurements"]["periods"][0][1]["timings"][2]["launch"][:2] = [405, 8]
        elif mutate == "outputs":
            bad["layout_test"]["outputs"]["device.f32"] = "d"*64
        else:
            screen["routes"]["train"][0][1][-1] = 255
        assert paired_watch.judge(bad)["status"] == "invalid", mutate


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library required")
def test_layout_lineage_binds_local_parent_probes_worker_header_and_rollback(
        archive, original, tmp_path, monkeypatch):  # noqa: F811
    base = {k: v for k, v in archive["scope"].items() if k not in ("shape", "binary", "generated_sha256")}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    base["hardware"].update(cc="8.6", device_sha256="c"*64, driver="fixture", vram_mib=46000)
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, jobs=1, state=tmp_path, layout_routes=routes())
    memory = Memory(tmp_path / "experience")
    for i, digit in enumerate("bc"):
        h = journal.load(memory, base)
        assert h.state.generation == i
        calibration = memory.append(journal.CALIBRATION, base, {"timings": timings, "binary": origin, "at_ns": i})
        binary = {**origin, "libggml-cuda.so": digit * 64}
        check = _isolated(memory, base, h, monkeypatch) if i else None
        screen, confirmation = _screen(args, h, monkeypatch, binary) if i else (None, None)
        proposal, model = journal.propose(memory, base, h, calibration, timings, screen=screen)
        data, source, canary = _comparison(archive, base, h, model["shape"], binary, 100, 88, origin)
        header = None
        if i:
            plan = model["strategy"]
            assert model["shape"] == h.champion["shape"]
            data["scope"]["strategy"] = plan
            data.update(screen=screen, confirmation=confirmation, layout_test=check)
            _telemetry(canary, plan)
            for period in data["rounds"]:
                arm = next(a for a in period["arms"] if a["name"] == "B")
                for phase in ("before", "after"):
                    _telemetry(arm[phase], plan)
            _invalid_trials(data)
            header = layout_codegen.generate(original[0]["src/ggml-cuda/mmq.cuh"], tuple(plan["layout"]["bits"]))
            with pytest.raises(ValueError, match="active decision"):
                journal.check_layout(plan, "0"*64, header)
            with pytest.raises(ValueError, match="counter"):
                journal.check_canary(dict(canary, prefill=dict(canary["prefill"], layout_calls=10)), data["scope"])
        verdict = reduction_session.watch(data)
        assert verdict["passed"], verdict["reasons"]
        trial = memory, base, h, proposal, data, source, journal.ORACLE, verdict, canary, .1
        if i:
            for bad in (None, header+b" "):
                with pytest.raises(ValueError, match="header artifact"):
                    journal.decide(*trial, layout_header=bad)
        journal.decide(*trial, layout_header=header)

    memory = Memory(memory.root)
    restarted = journal.load(memory, base)
    assert restarted.state.generation == 2
    assert memory.read_artifact(restarted.state.active, "layout.cuh") == header
    assert generations._routes(args, restarted, memory, base) == routes()
    subsequent = ttft_policy.start(restarted.champion, restarted.trials, protocol=layout_policy.PROTOCOL,
                                   routes=routes(), parent=restarted.state.active, screen_binary=dict.fromkeys(paired_watch.NATIVE.values(), "f"*64))
    assert subsequent["baseline"] == plan
    assert subsequent["layout"]["parent"] == restarted.state.active
    assert subsequent["layout"]["sha256"] == plan["layout"]["sha256"]
    seeds, _ = ttft_policy._design(subsequent)
    assert seeds[0] == plan
    assert all(p["layout"]["parent"] == restarted.state.active
               and ttft_policy._key(p) != ttft_policy._key(plan) for p in seeds[1:])
    assert journal.load(memory, dict(base, hardware={"cc": "8.9"})).champion is None
    foreign = Memory(tmp_path / "import")
    assert foreign.import_file(memory.export(tmp_path / "portable.zip")) > 0
    assert journal.load(foreign, base).champion is None
    with pytest.raises(ValueError, match="differs from journal"):
        layout_check.verify(foreign, base, data)
    layout_check.verify(foreign, base, data, local=False)
    with closing(sqlite3.connect(foreign.root / DB)) as con, con:
        changed = con.execute("UPDATE blobs SET data=? WHERE digest=?",
                              (b"corrupted", check["outputs"]["device.f32"]))
        assert changed.rowcount == 1
    with pytest.raises(ValueError, match="damaged experience artifact"):
        layout_check.verify(foreign, base, data, local=False)
    journal.withdraw(memory, base, restarted, "operator")
    prior = journal.load(memory, base)
    assert prior.champion == h.champion and prior.state.active == h.state.active
    journal.withdraw(memory, base, prior, "operator")
    rolled = journal.load(memory, base)
    assert rolled.champion is None and rolled.origin == origin


def test_step_stops_before_rebuilding_when_device_check_fails(tmp_path, monkeypatch):
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, evolve=True, layout_traces=tmp_path / "routes")
    args.layout_traces.write_text(json.dumps(routes()))
    h = SimpleNamespace(champion={"shape": [256, 32]}, state=SimpleNamespace(active="a"*64), trials=[])
    monkeypatch.setattr(generations, "_current", lambda *args: None)
    monkeypatch.setattr(strategy_search, "build", lambda *a, **kw: pytest.fail("premature service build"))

    def reject(memory, checkout, base, parent, data):
        assert data == routes() and parent == h.state.active
        raise ValueError("device mismatch")

    monkeypatch.setattr(layout_check, "require", reject)
    with pytest.raises(ValueError, match="device mismatch"):
        generations.step(args, None, {"hardware": {"cc": "8.6"}}, h, tmp_path)


def test_probe_loader_uses_only_frozen_worker_and_checks_post_run_identity(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    plan = dict(ttft_policy.DEFAULT, layout=layout_policy.select(routes(), "a"*64))
    binary = dict.fromkeys(paired_watch.NATIVE.values(), "b"*64)
    args = SimpleNamespace(state=tmp_path, bindings=tmp_path, build=tmp_path, model=tmp_path/"model", timeout=90)
    execution = _dispatch(plan, binary)
    frozen = tmp_path / "frozen"
    verified = MagicMock(return_value=frozen)
    process = MagicMock(returncode=0)
    process.communicate.return_value = json.dumps({"execution": execution}).encode(), None
    start = MagicMock(return_value=process)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/competing")
    monkeypatch.setenv("GGML_BACKEND_PATH", "/alternate")
    monkeypatch.setenv("IRONMULE_MOE_HEADER", "wrong")
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(os, "killpg", MagicMock())
    monkeypatch.setattr(generation_build, "_verified", verified)
    assert strategy_search._probe(args, tmp_path, plan, "one", frozen=binary)["execution"] == execution
    env = start.call_args.kwargs["env"]
    assert env["IRONMULE_MOE_HEADER"] == execution["header"] and env["IRONMULE_MOE_TRACE"] == "1"
    assert env["LLAMA_CPP_LIB_PATH"] == env["LD_LIBRARY_PATH"] == str(frozen)
    assert "GGML_BACKEND_PATH" not in env
    assert verified.call_count == 2 and verified.call_args_list[0] == verified.call_args_list[1]
    verified.side_effect = [frozen, ValueError("changed after probe")]
    with pytest.raises(ValueError, match="changed after probe"):
        strategy_search._probe(args, tmp_path, plan, "two", frozen=binary)


def test_broken_shared_image_ends_screen_immediately(tmp_path, monkeypatch):
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    binary = {**origin, "libggml-cuda.so": "b"*64}
    args = SimpleNamespace(state=tmp_path, bindings=tmp_path, build=tmp_path, jobs=1, layout_routes=routes())
    h = SimpleNamespace(state=SimpleNamespace(active="f"*64), trials=[],
                        champion={"hardware": {"cc": "8.6"}, "binary": origin, "shape": [256, 64]})
    seen = []

    def probe(args, folder, plan, label, *, frozen):
        seen.append(label)
        if "layout" in plan:
            raise ValueError("device counter missing")
        return dict(_per_request(plan), execution=_dispatch(plan, frozen))

    monkeypatch.setattr(strategy_search, "build", lambda *a, **kw: None)
    monkeypatch.setattr(generation_build, "freeze", lambda *a: None)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: binary)
    monkeypatch.setattr(strategy_search, "_probe", probe)
    with pytest.raises(RuntimeError, match="aborted layout screen"):
        strategy_search.search(args, tmp_path, h)
    assert seen == ["screen-0", "screen-1"]
    partial = json.loads((tmp_path / "screen.json").read_bytes())
    assert partial["rows"][-1]["error"] == "ValueError"
    with pytest.raises(ValueError):
        evolution.validate_screen(partial, partial["rows"][-1]["plan"], h.champion)


def test_regular_waves_cannot_borrow_launches_from_mixed_prompts():
    plan = dict(ttft_policy.DEFAULT, layout=layout_policy.select(routes(), "a"*64))
    binary = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    valid = _dispatch(plan, binary)
    for index in range(8):
        info = copy.deepcopy(valid)
        info["calls"][index] -= 1
        info["calls"][-1] += 1
        with pytest.raises(ValueError, match="per-wave"):
            layout_policy.execution({"execution": info}, plan, binary)
    for calls in (valid["calls"][:-1], [*valid["calls"][:-1], True], [*valid["calls"][:-1], -1],
                  [*valid["calls"][:-1], 2**63], [*valid["calls"], 0]):
        with pytest.raises(ValueError, match="per-wave"):
            layout_policy.execution({"execution": dict(valid, calls=calls)}, plan, binary)
    for name in paired_watch.NATIVE:
        info = copy.deepcopy(valid)
        info["native"][name] = "d"*64
        with pytest.raises(ValueError, match="probe image"):
            layout_policy.execution({"execution": info}, plan, binary)
