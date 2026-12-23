"""Verify the frozen prefix screen and its private worker. All timings here are fixtures."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_profile_trial import panel  # noqa: F401
from test_short_wave_engine import streams, trial  # noqa: F401

from ironmule import ggml_binary, ttft_policy
from ironmule_product import ggml_bridge
from lab.portable_gpu import (
    kernel_profile,
    profile_overlap,
    profile_panel,
    profile_repeat,
    profile_watch,
    strategy_search,
    trial_worker,
)
from lab.portable_gpu import profile_trial as protocol


def _activate(monkeypatch):
    monkeypatch.setenv("IRONMULE_PROFILE_PREFIX", protocol.PREFIX)
    monkeypatch.setenv("IRONMULE_PROFILE_BEFORE", protocol.BEFORE)
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", protocol.SHORT_WAVE)


def test_new_source_pins_require_actual_eleven_size_imports(tmp_path):
    with pytest.raises(ValueError, match="overlay"):
        protocol.prefix_sources()
    root = tmp_path / "lab/portable_gpu"
    root.mkdir(parents=True)
    for k, body in profile_overlap.panel_sources(with_binding=True).items():
        (root / k).write_bytes(body)
    script = """
from pathlib import Path
from lab.portable_gpu import profile_trial as trial, profile_panel as panel, profile_repeat as repeat
from lab.portable_gpu import profile_watch, profile_overlap
import json
if not __debug__:
    raise RuntimeError("Enable assertions")
assert len(trial.prefix_sources()) == 5
assert trial.regression_rows() == {26} and profile_overlap.advise()["candidate"] == "paired-prefix"
report = json.loads((profile_overlap.RESULTS / "overlap-cpu-20261222.json").read_bytes())
assert report["build"] == profile_watch.PREFIX_BUILD == trial.PREFIX_BUILD
assert trial.PREFIX_HEADER == profile_watch.PREFIX_HEADER
assert trial.PREVIOUS_BEFORE == profile_watch.PREVIOUS_BEFORE
assert repeat.CELLS == 198 and panel.LENGTHS[-2:] == (52, 29)
rows = {n: {repeat.MODE: [{"gain": .01} for _ in range(18)]} for n in panel.LENGTHS}
def screen():
    return trial.nominate(dict(build=trial.PREFIX_BUILD, receipt="f"*64, **repeat.rank(rows)), prefix=True)
assert screen() == repeat.MODE
rows[29][repeat.MODE][-1]["gain"] = 0
assert screen() is None
del rows[29]
try:
    screen()
    raise AssertionError("legacy panel accepted")
except ValueError:
    pass
path = Path(repeat.__file__)
path.write_bytes(path.read_bytes() + b" ")
try:
    trial.prefix_sources()
    raise AssertionError("changed panel code accepted")
except ValueError:
    pass
"""
    subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, timeout=30, check=True,
                   env={"PATH": os.defpath, "PYTHONPATH": str(Path(__file__).resolve().parents[2])})


@pytest.mark.parametrize("damage", ["early", "old_j8", "old_j16", "stale", "partial", "device", "before",
                                     "lost", "tied", "old_grid", "history", None])
def test_no_qualification_without_both_fresh_panels(panel, damage, monkeypatch):  # noqa: F811
    args, base, digest, proof = panel
    args.action = "learn"
    _activate(monkeypatch)
    monkeypatch.setattr(protocol, "prefix_sources", list)
    monkeypatch.setattr(protocol, "PREFIX_BUILD", proof["build"])
    monkeypatch.setattr(profile_panel, "LENGTHS", protocol.HISTORICAL_ROWS + (29,))
    monkeypatch.setattr(profile_repeat, "CELLS", 198)
    monkeypatch.setattr(protocol.time, "time_ns", lambda: protocol.PREFIX_AFTER_NS - int(damage == "early"))
    proof["summary"][protocol.MODE]["wins"] = 198
    if damage == "old_j8":
        proof["summary"][protocol.MODE]["wins"] = 180
    elif damage == "old_j16":
        monkeypatch.setenv("IRONMULE_PROFILE_PAIR", protocol.PREVIOUS_BEFORE[1])
    elif damage == "stale":
        monkeypatch.setattr(protocol, "PREVIOUS_BEFORE", (digest, protocol.PREVIOUS_BEFORE[1]))
    elif damage == "partial":
        proof["copy"]["summary"]["fixed-pair"]["wins"] = 17
    elif damage == "device":
        proof["copy"]["hardware"] = dict(proof["hardware"], device_sha256="b"*63+"c")
    elif damage == "before":
        monkeypatch.delenv("IRONMULE_PROFILE_BEFORE")
    elif damage == "lost":
        proof["summary"][protocol.MODE]["worst"] = -.01
    elif damage == "tied":
        proof["summary"][protocol.MODE]["ties"] = 1
    elif damage == "old_grid":
        monkeypatch.setattr(profile_panel, "LENGTHS", protocol.HISTORICAL_ROWS)
    elif damage == "history":
        monkeypatch.setattr(profile_overlap, "advise", lambda: None)
    if damage:
        with pytest.raises(ValueError):
            protocol.bind(args, base, digest)
        assert base["runtime"] == {}
    else:
        protocol.bind(args, base, digest)
        runtime = base["runtime"]
        assert runtime["paired_prefix"] == profile_watch.PREFIX == ttft_policy.PREFIX
        assert runtime["profile_mmq"]["version"] == profile_watch.PREFIX_VERSION == ttft_policy.PREFIX_VERSION
        assert runtime["before_send"] == protocol.BEFORE and runtime["short_wave"] == protocol.SHORT_WAVE


@pytest.fixture
def worker(trial, monkeypatch):  # noqa: F811
    engine, calls = trial
    engine._moe_burst = True
    engine.L.llama_cpp = SimpleNamespace(_lib=object())
    _activate(monkeypatch)
    for key, value in (("BURST", "1"), ("ORDERED", "0"), ("GATHER", "0")):
        monkeypatch.setenv("IRONMULE_MOE_" + key, value)
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", "a" * 64)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", "b" * 64)
    state = SimpleNamespace(engine=engine, calls=calls, header=protocol.PREFIX_HEADER, stagger=0, suffix=39)
    image = SimpleNamespace(
        ironmule_profile_mmq_sha256=lambda: state.header.encode(),
        ironmule_profile_pair_calls=lambda: 39,
        ironmule_profile_mmq_calls=lambda: state.stagger + sum(
            state.suffix if len(call) == 29 else 39 for call in calls if len(call) > 2),
    )
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (image, True))
    monkeypatch.setattr(ggml_binary, "loaded_objects", lambda _: {"backend/CUDA": "c" * 64})
    return state


def test_worker_credits_actual_split_and_rejects_counter_rewind(worker):
    from tests.engine.test_load_bins import _jobs

    plan = dict(ttft_policy.DEFAULT, burst=1)
    for mode in (False, True):
        assert "IRONMULE_PROFILE_PREFIX" not in trial_worker._environment(mode)
    with pytest.raises(ValueError):
        ggml_bridge._profile_mmq_counter(worker.engine, ttft_policy.DEFAULT)
    read = ggml_bridge._profile_mmq_counter(worker.engine, plan)
    before = read()
    worker.engine.run(_jobs([55, 26]))
    after = read()
    assert list(map(len, worker.calls[:2])) == [52, 29]
    assert after[profile_watch.FIELD] - before[profile_watch.FIELD] == 78
    assert after[profile_watch.PREFIX_FIELD] == after[profile_watch.SHORT_FIELD] == 1
    worker.header = protocol.HEADER
    with pytest.raises(ValueError, match="header"):
        read()
    worker.header = protocol.PREFIX_HEADER
    worker.engine.profile_prefix_steps = 0
    with pytest.raises(ValueError, match="decreasing"):
        read()


@pytest.mark.parametrize("role,burst", [("control", 0), ("candidate", 1)])
def test_frozen_probe_cannot_inherit_or_invert_candidate_role(role, burst, monkeypatch, tmp_path):
    captured = []

    class Process:
        pid, returncode = 12345, 0

        def __init__(self, command, *, env, **kwargs):
            captured.append(env)

        def communicate(self, timeout):
            return b'{}', None

        def poll(self):
            return self.returncode

    _activate(monkeypatch)
    monkeypatch.setattr(strategy_search.subprocess, "Popen", Process)
    monkeypatch.setattr(strategy_search.os, "killpg", lambda *_: None)
    monkeypatch.setattr(strategy_search.generation_build, "_verified", lambda *_: tmp_path)
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, state=tmp_path, model=tmp_path, timeout=1)
    frozen = {"libggml-cuda.so": "d" * 64, "libllama.so": "e" * 64}
    for selected in (None, protocol.PREFIX):
        strategy_search._probe(args, tmp_path, dict(ttft_policy.DEFAULT, burst=burst), "probe",
                               frozen=frozen, profile_role=role, paired_prefix=selected)
        assert captured[-1]["IRONMULE_J8_PROBE"] == role + "/" + "d"*64
        assert captured[-1].get("IRONMULE_PROFILE_PREFIX") == selected
    with pytest.raises(ValueError, match="unbound prefix"):
        strategy_search._probe(args, tmp_path, dict(ttft_policy.DEFAULT, burst=1-burst), "probe",
                               frozen=frozen, profile_role=role, paired_prefix=protocol.PREFIX)
    assert len(captured) == 2


@pytest.mark.parametrize("fault", [None, "control", "serial", "stale", "missing", "earlier", "no_suffix", "old"])
def test_direct_probe_requires_the_real_worker_split_and_both_launches(worker, fault, monkeypatch):
    engine = worker.engine
    role = "control" if fault == "control" else "candidate"
    if role == "control":
        monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (SimpleNamespace(), True))
    monkeypatch.setenv("IRONMULE_J8_PROBE", role + "/" + "c"*64)

    def task(n):
        return SimpleNamespace(key=str(n), prompt=n, limit=1, grade=lambda tokens: tokens == [n + 1])

    def stagger(engine, tokenizer, tasks, split, prompts, *, staggered):
        worker.stagger += 39
        engine.profile_regroups = int(split == 7 and role == "candidate")
        if fault == "earlier":
            engine.profile_prefix_steps = 1
        return [{"correct": True}] * 16

    tasks = [task(26), task(26), task(31), task(55)] * 4
    monkeypatch.setattr(kernel_profile, "panel", lambda _: {
        "2+14": (tasks, 2), "7+9": (tasks, 7), "tail2": ([task(55), task(26)], None),
    })
    monkeypatch.setattr(kernel_profile, "_run", stagger)
    monkeypatch.setattr(engine, "_clear", lambda: None)
    tokenizer = SimpleNamespace(decode=list, apply_chat_template=lambda msg, **kw: [msg[0]["content"]]*msg[0]["content"])
    if fault == "serial":
        monkeypatch.setattr(engine, "enable_profile_prefix", lambda: None)
    elif fault == "stale":
        engine.profile_prefix_steps = 1
    elif fault == "no_suffix":
        worker.suffix = 0
    elif fault == "old":
        worker.header = protocol.HEADER
    proof = {} if fault not in ("control", "missing") else None
    times = []

    def run():
        return protocol.challenge(engine, tokenizer, "d"*64, staggered=[], short_wave=times, prefix_dispatch=proof)

    if fault in (None, "control"):
        assert len(run()) == 64 and [r[0] for r in times] == [26, 55]
        if fault is None:
            assert proof == {"steps": 1, "j8": 78, "j16": 0}
            assert list(map(len, worker.calls)) == [52, 29]
        else:
            assert sorted(map(len, worker.calls)) == [26, 55]
            assert not engine.profile_prefix_steps
    else:
        with pytest.raises(ValueError):
            run()
        assert not proof
