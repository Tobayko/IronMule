"""AG10: the ggml engine's agent -- world model, simulation, dreaming, switch and revert, persistence. No llama.cpp."""

import json
import math
import os
import random

import pytest

from ironmule.ggml_agent import GgmlAgent, StepCost, configs_from_measurement, dream, simulate

# Shaped after SEQ1's measurement on a 4-vCPU Xeon (Qwen3-4B Q8_0): one row about 90 ms, 16 rows 129 ms, 32 rows 185 ms.
NARROW = {"seqs": 16, "settings": {"flash_attn": True}, "seq_ctx": 2048, "step_one": 0.090, "step_full": 0.129,
          "prefill_per_1k": 2.5}
WIDE = {"seqs": 32, "settings": {"flash_attn": True, "kv_q8": True}, "seq_ctx": 2048, "step_one": 0.092,
        "step_full": 0.185, "prefill_per_1k": 2.6}


def heavy(n=400, gap=0.02, seed=1):
    rng = random.Random(seed)
    return [(rng.expovariate(1 / gap), rng.randint(20, 120), rng.randint(40, 200)) for _ in range(n)]


def light(n=400, gap=8.0, seed=2):
    rng = random.Random(seed)
    return [(rng.expovariate(1 / gap), rng.randint(20, 120), rng.randint(40, 200)) for _ in range(n)]


def test_step_cost_learns_a_changed_machine():
    cost = StepCost.from_measurement(16, 0.09, 0.129, 2.5)
    rng = random.Random(0)
    for _ in range(600):  # the true machine is twice as slow per row as measured
        rows, prompt, kv = rng.randint(1, 16), rng.choice([0, 0, 0, 80]), rng.randint(0, 3000)
        cost.update(rows, prompt, kv, 0.085 + 0.0052 * rows + 0.0025 * prompt + 0.00001 * kv)
    assert abs(cost.theta[1] - 0.0052) < 5e-4 and abs(cost.predict(8, 0, 1000) - (0.085 + 0.0416 + 0.01)) < 0.005


def test_simulation_counts_every_token_and_serves_in_order():
    cost = StepCost([0.1, 0.0, 0.0, 0.0])
    one = simulate(cost, 1, [(0.0, 10, 3), (0.0, 10, 3)])
    assert one["tokens"] == 6 and abs(one["seconds"] - 0.6) < 1e-9  # one at a time: 3 steps each
    two = simulate(cost, 2, [(0.0, 10, 3), (0.0, 10, 3)])
    assert two["tokens"] == 6 and abs(two["seconds"] - 0.3) < 1e-9 and two["tok_s"] > one["tok_s"]


def test_dreaming_prefers_the_wider_configuration_under_heavy_traffic_only():
    configs = {"w16": NARROW, "w32-kv8": WIDE}
    costs = {k: StepCost.from_measurement(v["seqs"], v["step_one"], v["step_full"], v["prefill_per_1k"])
             for k, v in configs.items()}
    busy = dream(configs, costs, "w16", heavy(), random.Random(0))["candidates"]["w32-kv8"]
    quiet = dream(configs, costs, "w16", light(), random.Random(0))["candidates"]["w32-kv8"]
    assert busy["low"] > 0.2 and busy["ttft_ratio"] < 1.0
    assert abs(quiet["gain"]) < 0.03  # a quiet server gains nothing from width


def make_agent(tmp_path, memory):
    agent = GgmlAgent(tmp_path, {"machine": "test"}, {"w16": NARROW, "w32-kv8": WIDE}, "w16")
    t = 0.0
    for gap, prompt, answer in memory:
        t += gap
        agent.observe_request(t, prompt, answer)
    return agent


def test_agent_switches_under_heavy_traffic_and_keeps_a_switch_the_live_steps_confirm(tmp_path):
    agent = make_agent(tmp_path, heavy(200))
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    assert agent.current == "w32-kv8" and agent.trial is not None
    for rows in range(1, 33):  # live steps as measured
        agent.observe_step(rows, 0, 2000, 0.089 + 0.003 * rows)
    for gap, prompt, answer in heavy(100, seed=5):
        agent.observe_request(agent._last_arrival + gap, prompt, answer)
    assert agent.idle() is None and agent.trial is None and agent.current == "w32-kv8"
    again = make_agent(tmp_path, [])
    assert again.current == "w32-kv8" and again.persistence == "restored"
    for shared, configs in [(8, agent.configs), (None, {**agent.configs, "w16": {**NARROW, "step_full": .17}})]:
        changed = GgmlAgent(tmp_path, agent.binding, configs, "w16", shared_cap=shared)
        assert changed.current == "w16" and changed.persistence == "traffic_only"
        assert changed.memory == agent.memory and changed.requests == 300
        assert not changed.history and not changed.observations and not any(changed.live.values())
        assert changed.idle() is None and changed.recovery["since"] == 300


def test_agent_reverts_when_live_steps_show_the_wider_one_is_slow(tmp_path):
    agent = make_agent(tmp_path, heavy(200))
    for _ in range(20):  # the incumbent served as measured
        for rows in range(1, 17):
            agent.observe_step(rows, 0, rows * 100, 0.0874 + 0.0026 * rows)
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    assert agent.idle() is None and agent.history[-1]["action"] == "watch"  # no traffic since the switch yet
    for _ in range(40):  # on this machine the 8-bit cache turns out to cost far more per row
        for rows in (4, 16, 32):
            agent.observe_step(rows, 0, 2000, 0.09 + 0.012 * rows)
    for gap, prompt, answer in heavy(100, seed=6):
        agent.observe_request(agent._last_arrival + gap, prompt, answer)
    assert agent.idle() == "w16" and "w32-kv8" in agent.rejected
    # Power loss after the withdrawal, before the physical context switch.
    interrupted = GgmlAgent(tmp_path, agent.binding, agent.configs, "w16")
    assert interrupted.current == "w16" and "w32-kv8" in interrupted.rejected
    agent.switched("w16")
    assert agent.idle() is None  # rejected: not tried again before RETRY_AFTER requests


@pytest.mark.parametrize("event", ["idle", "close"])
def test_short_chats_accumulate_without_granting_a_trial(tmp_path, event):
    import threading

    from ironmule_product.ggml_bridge import GgmlBridge

    for index in range(3):
        agent = make_agent(tmp_path, [(0., 55 + index, 2)])
        agent.observe_step(1, 0, index, .07)
        if event == "idle":
            assert agent.idle() is None
        else:
            closed = []
            bridge = GgmlBridge.__new__(GgmlBridge)
            bridge._agent, bridge._stop, bridge._run_lock = agent, threading.Event(), threading.Lock()
            bridge._engine = type("Engine", (), {"close": lambda _: closed.append(1)})()
            bridge.close()
            assert closed == [1]
    restored = make_agent(tmp_path, [])
    assert restored.requests == restored.live["w16"] == 3
    assert [row[1] for row in restored.memory] == [55, 56, 57]
    assert restored.current == "w16" and not restored.observations
    assert not restored.trial and not restored.rejected and not restored.history


def test_dream_windows_cannot_turn_brief_sessions_into_an_invented_burst(tmp_path):
    from ironmule.ggml_agent import windows

    for session in range(6):
        agent = make_agent(tmp_path, [(.001, 50 + session, 16)] * 8)
        assert agent.idle() is None
    agent = make_agent(tmp_path, [])
    assert agent.requests == 48 and not agent.history
    assert windows(list(agent.memory), random.Random(1)) == []
    assert {row[1] for row in agent.memory} == set(range(50, 56))
    for session in range(2):
        agent = make_agent(tmp_path, [(.001, 80 + session, 16)] * 49)
        agent.idle()
    sampled = windows(list(make_agent(tmp_path, []).memory), random.Random(2), count=200)
    assert len(sampled) == 200 and all(len(window) == 32 for window in sampled)
    assert all(len({x[1] for x in window}) == 1 for window in sampled)
    assert {window[0][1] for window in sampled} == {80, 81}


@pytest.mark.parametrize("damage", ["overflow", "nan", "negative", "infinite"])
def test_incomplete_worker_steps_cannot_train_or_install_a_width(tmp_path, monkeypatch, damage):
    from ironmule import ggml_agent

    monkeypatch.setattr(ggml_agent, "MAX_BUFFERED_STEPS", 8)
    agent = make_agent(tmp_path, heavy(200))
    for _ in range(80 if damage == "overflow" else 7):
        agent.observe_step(1, 0, 10, .09)
    if damage == "overflow":
        assert len(agent._steps) <= 9
    else:
        agent.observe_step(1, 0, 10, {"nan": float("nan"), "infinite": float("inf"), "negative": -.01}[damage])
    assert agent.idle() is None
    assert agent.current == "w16" and agent.trial is None and not agent.rejected
    assert agent.live["w16"] == 0 and not agent.observations
    assert agent.history[-1]["reason"] == "incomplete step observations"
    assert agent.status()["incomplete_intervals"] == 1
    again = make_agent(tmp_path, [])
    assert again.recovery["serving"] == "w16" and again.status()["incomplete_intervals"] == 1


def test_a_predicted_gain_alone_cannot_keep_a_trial_after_its_traffic_window(tmp_path):
    agent = make_agent(tmp_path, heavy(200))
    agent.live["w32-kv8"] = 20  # observations from an earlier deployment do not count
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    for gap, prompt, answer in heavy(120, seed=5):
        agent.observe_request(agent._last_arrival + gap, prompt, answer)
    assert agent.idle() == "w16" and agent.history[-1]["action"] == "revert"
    assert agent.history[-1]["reason"] == "missing trial step observations"
    assert not agent.rejected  # lack of evidence cannot establish a performance loss
    assert make_agent(tmp_path, []).current == "w16"


def test_agent_stays_on_a_quiet_server_and_its_state_survives_a_restart(tmp_path):
    agent = make_agent(tmp_path, light(120))
    assert agent.idle() is None and agent.history[-1]["action"] == "stay"
    again = GgmlAgent(tmp_path, {"machine": "test"}, {"w16": NARROW, "w32-kv8": WIDE}, "w16")
    assert again.requests == 120 and len(again.memory) == 120
    other = GgmlAgent(tmp_path, {"machine": "other"}, {"w16": NARROW, "w32-kv8": WIDE}, "w16")
    assert other.requests == 0  # another binding starts fresh


@pytest.mark.parametrize("damage", ["current", "learned", "truncated", "wrong_type", "matrix", "bad_tail"])
def test_ggml_state_cannot_install_an_edited_width_or_partial_fit(tmp_path, damage):
    agent = make_agent(tmp_path, light(120))
    assert agent.idle() is None
    saved = json.loads(agent.path.read_bytes())
    if damage == "current":
        saved["current"] = "w32-kv8"
    elif damage == "learned":
        saved["requests"] += 1
    elif damage == "wrong_type":
        saved = []
    elif damage in ("matrix", "bad_tail"):
        from ironmule_product import learning_store

        # A writer bug with intact authentication must still fail schema checks atomically.
        saved, _ = learning_store.verify(agent.path, saved)
        saved["current"] = "w32-kv8"
        if damage == "matrix":
            saved["costs"]["w16"]["p"] = [[-1]]
        else:
            saved["history"].append(42)
        learning_store.write_current(agent.path, saved, agent._receipt)
    if damage not in ("matrix", "bad_tail"):
        agent.path.write_bytes(b'{"version":' if damage == "truncated" else json.dumps(saved).encode())
    again = GgmlAgent(tmp_path, agent.binding, agent.configs, "w16")
    assert again.current == "w16" and again.requests == 0 and not again.memory
    assert not again.trial and not again.rejected and not again.history
    assert list(agent.path.parent.glob(agent.path.name + ".rejected-*"))
    assert len(again.costs["w16"].p) == 4
    again.observe_step(1, 0, 1000, .1)
    assert again.learn() == 1


@pytest.mark.parametrize("kind", ["link", "hardlink", "temporary", "directory"])
def test_ggml_state_writes_use_private_files_and_never_redirect(tmp_path, kind):
    target = tmp_path / "outside"
    target.write_bytes(b"untouched")
    target.chmod(0o600)
    if kind == "directory":
        folder = tmp_path / "elsewhere"
        folder.mkdir(mode=0o700)
        (tmp_path / "ggml-agent").symlink_to(folder)
    agent = make_agent(tmp_path, light(120))
    if kind != "directory":
        agent.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if kind == "link":
        agent.path.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, agent.path)
    elif kind == "temporary":
        agent.path.with_suffix(".tmp").symlink_to(target)
    agent.idle()
    assert target.read_bytes() == b"untouched"
    if kind == "temporary":
        assert agent.path.stat().st_mode & 0o077 == 0
    elif kind == "directory":
        assert not list(folder.iterdir())
    else:
        assert agent.path.samefile(target)


def test_a_stale_worker_cannot_replace_newer_traffic_or_start_an_untracked_trial(tmp_path):
    first = make_agent(tmp_path, light(120))
    stale = make_agent(tmp_path, heavy(200))
    assert first.idle() is None
    valid = first.path.read_bytes()
    assert stale.idle() is None
    assert stale.save_error and stale.current == "w16" and stale.trial is None
    assert first.path.read_bytes() == valid
    assert make_agent(tmp_path, []).memory == first.memory


def test_an_old_authentic_width_cannot_undo_a_later_recovery(tmp_path):
    agent = make_agent(tmp_path, light(120))
    agent.switched("w32-kv8")
    previous = agent.path.read_bytes()
    assert make_agent(tmp_path, []).current == "w32-kv8"
    agent.switch_failed("w32-kv8", "w16")
    agent.switched("w16")
    agent.path.write_bytes(previous)  # correctly signed, but superseded by a recovery
    resumed = make_agent(tmp_path, [])
    assert resumed.persistence == "rejected" and resumed.current == "w16"
    assert not resumed.history and not resumed.requests
    resumed.observe_request(1, 26, 3)
    resumed.flush()
    assert not resumed.save_error and make_agent(tmp_path, []).requests == 1


def test_interrupted_receipt_cannot_activate_a_replacement_on_restart(tmp_path, monkeypatch):
    from ironmule_product import state

    agent = make_agent(tmp_path, light(120))
    agent.flush()
    atomic = state._atomic_write

    def interrupt(path, *args, **kwargs):
        if path.name.endswith(".current.json"):
            raise OSError("no space for receipt")
        return atomic(path, *args, **kwargs)

    monkeypatch.setattr(state, "_atomic_write", interrupt)
    agent.switched("w32-kv8")
    assert agent.save_error
    recovered = make_agent(tmp_path, [])
    assert recovered.current == "w16" and recovered.persistence == "rejected"
    assert recovered.trial is None and not recovered.history


def test_trial_requires_its_recovery_point_to_be_written(tmp_path, monkeypatch):
    from ironmule_product import learning_store

    def full(*_):
        raise OSError("no space")

    agent = make_agent(tmp_path, heavy(200))
    monkeypatch.setattr(learning_store, "write", full)
    assert agent.idle() is None
    assert agent.current == "w16" and agent.trial is agent.pending_switch is None
    assert agent.save_error and agent.history[-1]["action"] == "stay"


def test_decisions_are_microseconds():
    import time

    agent = GgmlAgent(None, {"m": 1}, {"w16": NARROW, "w32-kv8": WIDE}, "w16")
    started = time.perf_counter()
    for _ in range(10000):
        _ = agent.current
        agent.observe_step(16, 0, 1000, 0.1)
    assert (time.perf_counter() - started) / 10000 < 20e-6


def test_configs_from_measurement():
    rows = [{"settings": {"flash_attn": True}, "step_s": {"8": 0.11, "16": 0.13}, "step_one_s": {"8": 0.09, "16": 0.09}},
            {"settings": {"flash_attn": True, "kv_q8": True}, "step_s": {"32": 0.19}}]
    configs = configs_from_measurement(rows, 2048)
    assert set(configs) == {"w8-fa", "w16-fa", "w32-fa-kv8"} and configs["w32-fa-kv8"]["step_one"] == 0.19
    long = [{"settings": {"flash_attn": False}, "step_s": {"16": 0.21}, "step_long_s": {"16": 0.29}, "long_ctx": 512,
             "short_ctx": 64}]
    assert abs(configs_from_measurement(long, 2048)["w16"]["kv_per_1k"] - 0.08 / (448 * 16 / 1000)) < 1e-9


def test_dreaming_chooses_attention_by_the_traffic_context():
    """Shaped after KV1 on a 4-vCPU Xeon (Qwen3-4B, 16 sequences): flash attention is cheaper per step at short
    contexts, llama.cpp's matmul attention cheaper per attended token."""
    fa = {"seqs": 16, "settings": {"flash_attn": True}, "seq_ctx": 2048, "step_one": 0.093, "step_full": 0.157,
          "kv_per_1k": 0.021}
    mm = {"seqs": 16, "settings": {}, "seq_ctx": 2048, "step_one": 0.116, "step_full": 0.213, "kv_per_1k": 0.013}
    configs = {"w16-fa": fa, "w16": mm}
    costs = {k: StepCost.from_measurement(v["seqs"], v["step_one"], v["step_full"], 0.0, v["kv_per_1k"])
             for k, v in configs.items()}
    rng = random.Random(3)
    short = [(rng.expovariate(1 / 0.02), rng.randint(20, 60), rng.randint(40, 120)) for _ in range(300)]
    long = [(rng.expovariate(1 / 0.02), rng.randint(1500, 1800), rng.randint(40, 120)) for _ in range(300)]
    assert dream(configs, costs, "w16-fa", short, random.Random(0))["candidates"]["w16"]["gain"] < 0
    assert dream(configs, costs, "w16-fa", long, random.Random(0))["candidates"]["w16"]["low"] > 0.03


def test_the_bridge_feeds_the_agent_and_switches_the_engine_between_runs(tmp_path, monkeypatch):
    """The ggml bridge with a stand-in engine: every served request enters the traffic memory, every step the world
    model, and the agent's switch rebuilds the engine's context under the run lock."""
    import threading
    import time

    from ironmule_product.ggml_bridge import GgmlBridge

    class Engine:
        seqs, settings, gpu_layers, observer = 16, {"flash_attn": True}, 0, None

        def __init__(self):
            self.reconfigured = []

        def run(self, jobs, admit=None):
            for job in jobs:
                self.observer(len(jobs), len(job.ids), 100, 0.1)
                job.tokens, job.reason = [5] * job.limit, "length"
            return jobs

        def reconfigure(self, seqs, settings):
            self.reconfigured.append((seqs, dict(settings)))
            self.seqs, self.settings = seqs, dict(settings)

        def summary(self):
            return {"steps": 0, "speculation": "off"}

    class Tokenizer:
        def decode(self, ids):
            return "x" * len(ids)

    monkeypatch.setattr(threading.Thread, "start", lambda self: None)  # no idle thread: the test calls the agent
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._tokenizer, bridge._eos = Engine(), Tokenizer(), (0,)
    bridge._gguf_sha256, bridge._speculate = "0" * 64, False
    bridge._run_lock, bridge._last_run, bridge._agent, bridge._stop = threading.Lock(), time.monotonic(), None, None
    bridge._demand_lock = threading.Lock()
    bridge._arrival_epoch = bridge._demand = 0
    bridge._gate = {"agent": {"configs": {"w16-fa": NARROW, "w32-fa-kv8": WIDE}, "incumbent": "w16-fa",
                              "root": str(tmp_path)}}
    bridge._stop = threading.Event()
    bridge._start_agent()
    assert bridge._engine.observer is not None and bridge._agent.current == "w16-fa"
    for _ in range(3):
        bridge.generate_many([[1, 2, 3]] * 20, 50)
    assert bridge._agent.requests == 60 and len(bridge._agent._steps) == 60
    bridge.generate_many([[3], [4]], [4, 4], hardware_probes=[True, False])
    assert bridge._agent.requests == 61 and len(bridge._agent._steps) == 62
    assert bridge._arrival_epoch == 4 and not bridge._demand
    bridge._last_run = 0
    bridge._switch("w32-fa-kv8", idle_epoch=3)  # a completed arrival invalidates an older proposal
    assert not bridge._engine.reconfigured
    bridge._switch("w32-fa-kv8")
    assert bridge._engine.reconfigured == [(32, {"flash_attn": True, "kv_q8": True})]
    assert bridge.counters()["ggml_agent"]["serving"] == "w32-fa-kv8"


@pytest.mark.parametrize("failure", ["allocation", "width", "settings", "both"])
def test_destructive_rebuild_recovers_or_stops_before_entering_a_closed_context(tmp_path, failure):
    import threading

    from ironmule_product.ggml_bridge import GgmlBridge

    opened = []
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._run_lock = threading.Lock()
    bridge._gate = None
    bridge._agent = make_agent(tmp_path, heavy(200))

    class Engine:
        gpu_layers, seqs, settings, valid = 0, 16, NARROW["settings"], True

        def reconfigure(self, seqs, settings):
            assert bridge._run_lock.locked()
            opened.append(seqs)
            self.valid = False  # the previous KV and context have already been released
            if failure == "both" or (failure == "allocation" and seqs == 32):
                raise MemoryError("not for the status API")
            self.valid = True
            self.seqs = 20 if seqs == 32 and failure == "width" else seqs
            self.settings = {} if seqs == 32 and failure == "settings" else settings

        def free_slots(self):
            assert self.valid
            return self.seqs

        def run(self, jobs, admit):
            assert self.valid
            return jobs

    bridge._engine = Engine()
    candidate = bridge._agent.idle()
    assert candidate == "w32-kv8"
    if failure == "both":
        with pytest.raises(RuntimeError, match="no verified"):
            bridge._switch(candidate)
        with pytest.raises(RuntimeError, match="no verified"):
            bridge._run_jobs([], None)
        with pytest.raises(RuntimeError, match="no verified"):
            bridge.free_slots()
    else:
        bridge._switch(candidate)
        assert bridge.free_slots() == 16 and bridge._run_jobs([1], None) == [1]
        assert bridge._engine.settings == NARROW["settings"]
    assert opened == [32, 16]
    assert bridge._agent.trial is bridge._agent.pending_switch is None
    assert bridge._agent.current == "w16" and "not for" not in str(bridge._agent.status())
    restarted = make_agent(tmp_path, [])
    assert restarted.current == "w16" and candidate in restarted.rejected
    assert restarted.idle() is None and restarted.recovery["serving"] == "w16"


def test_a_configuration_that_never_served_does_not_dream_its_prefill_free(tmp_path):
    """Seen live on 2026-11-13: the served configuration learned what a prompt costs (3.3 s per 1,000 tokens on that
    CPU) and the others, never served, priced it at zero, so the dream preferred any of them. With the startup
    measurement's prefill as an anchor, equal configurations stay equal."""
    same = {"seqs": 16, "settings": {"flash_attn": True}, "seq_ctx": 2048, "step_one": 0.093, "step_full": 0.134,
            "kv_per_1k": 0.01, "prefill_per_1k": 3.3}
    other = {**same, "settings": {}}
    agent = GgmlAgent(tmp_path, {"m": "live"}, {"w16-fa": same, "w16": other}, "w16-fa")
    rng = random.Random(4)
    t = 0.0
    for wave in range(10):  # waves of 12 requests with a long system prompt, all at once
        for k in range(12):
            agent.observe_request(t, 520, 48, 520 if wave == 0 else 30)
        for rows in range(1, 13):
            agent.observe_step(rows, 0, rows * 560, 0.09 + 0.003 * rows + 0.01 * rows * 0.56)
        agent.observe_step(0, 6000, 0, 3.3 * 6 * math.exp(rng.gauss(0, 0.03)))
        t += 10.0
    assert agent.idle() is None and agent.history[-1]["action"] == "stay"


def record_busy_window(agent, *, prompt, step, count=16):
    start = (agent._last_arrival or 0.0) + 10
    for i in range(count):
        arrival = start + i * 0.001
        agent.observe_request(arrival, prompt, 8, first=arrival + step, finished=arrival + 4 * step)


def test_a_real_regression_with_matching_traffic_withdraws_a_trial_early(tmp_path):
    agent = make_agent(tmp_path, heavy(47))
    assert agent.idle() is None
    record_busy_window(agent, prompt=1024, step=0.1)
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    record_busy_window(agent, prompt=1018, step=0.3)
    assert agent.idle() == "w16"  # 16 requests after switching rather than the old 64
    assert agent.history[-1]["observed"]["rate_ratio"] < 0.5
    scope = agent.history[-1]["observed"]["scope"]
    assert agent.idle() == "w16"  # the engine was busy at the previous reconfiguration attempt
    agent.switched("w16")
    again = GgmlAgent(tmp_path, {"machine": "test"}, agent.configs, "w16")
    assert again._observed_regression(scope, "w32-kv8", "w16")
    assert not again._observed_regression(scope, "w16", "w32-kv8")
    assert not again.rejected  # other workloads remain eligible


def test_trial_cannot_regress_on_unmatched_or_untimed_traffic(tmp_path):
    agent = make_agent(tmp_path, heavy(47))
    assert agent.idle() is None
    record_busy_window(agent, prompt=50, step=0.1)
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    record_busy_window(agent, prompt=1024, step=0.5)
    assert agent.idle() is None and agent.trial is not None
    for i in range(16):
        agent.observe_request(agent._last_arrival + 0.1, 50, 8)  # old or synthetic caller
    assert agent.idle() is None and agent.trial is not None
    assert len(agent.observations) == 2


def test_rollback_waits_for_a_new_consistent_trace_before_further_exploration(tmp_path, monkeypatch):
    import ironmule.ggml_agent as module

    agent = make_agent(tmp_path, heavy(47))
    assert agent.idle() is None
    record_busy_window(agent, prompt=1024, step=0.1)
    assert agent.idle() == "w32-kv8"
    agent.switched("w32-kv8")
    record_busy_window(agent, prompt=1024, step=0.3)
    assert agent.idle() == "w16"
    # A restart between deciding to revert and physically switching restores the qualified incumbent.
    agent = GgmlAgent(tmp_path, {"machine": "test"}, agent.configs, "w16")
    assert agent.current == "w16" and agent.recovery["matching"] == 0
    seen = []
    def consistent(_configs, _prices, _current, memory, _rng):
        seen.append([m[1] for m in memory])
        return {"candidates": {"w32-kv8": {"low": 0.10, "ttft_ratio": 0.90}}}
    monkeypatch.setattr(module, "dream", consistent)
    for prompt in [1024, 50, 50, 50]:
        record_busy_window(agent, prompt=prompt, step=0.1)
        assert agent.idle() is None and not seen
    record_busy_window(agent, prompt=50, step=0.1)
    assert agent.idle() == "w32-kv8"
    assert seen == [[50] * 64]  # prior documents cannot qualify a switch under the new chat traffic


def test_low_volume_after_rollback_supplies_fresh_arrivals_to_the_dream(tmp_path, monkeypatch):
    import ironmule.ggml_agent as module

    agent = make_agent(tmp_path, [])
    agent.recovery = {"serving": "w16", "since": 0, "scope": None, "matching": 0}
    agent.requests = 48
    agent.memory.extend(heavy(48))  # existing pre-recovery experience
    agent.recovery["since"] = agent.requests
    seen = []
    def fresh(_configs, _prices, _current, memory, _rng):
        seen.append(len(memory))
        return {"candidates": {}}
    monkeypatch.setattr(module, "dream", fresh)
    for i in range(64):
        agent.observe_request(1 + i * 10, 20 + i, 8)
        assert agent.idle() is None
    assert seen == [64]
    history = list(agent.history)
    assert agent.idle() is None and agent.history == history
    assert not agent.observations  # quiet traffic cannot directly promote or withdraw a configuration


def test_continually_changing_load_eventually_leaves_recovery_without_old_evidence(tmp_path, monkeypatch):
    import ironmule.ggml_agent as module

    agent = make_agent(tmp_path, heavy(80))
    agent.idle()
    agent.trial = agent.pending_switch = None
    agent.recovery = {"serving": agent.current, "since": agent.requests, "scope": None, "matching": 0}
    seen = []
    def fresh(_configs, _prices, _current, memory, _rng):
        seen.append(len(memory))
        return {"candidates": {}}
    monkeypatch.setattr(module, "dream", fresh)
    for i in range(module.RETRY_AFTER // 16):
        record_busy_window(agent, prompt=40 if i % 2 else 1200, step=0.1)
        agent.idle()
    assert seen == [module.RETRY_AFTER]
    assert agent.recovery is None


def test_gpu_burst_must_repay_actual_rebuilds_within_the_observed_window(tmp_path):
    # Four requests can run faster side by side after widening. Restoring the
    # incumbent consumes that saving for a small burst; 32 requests repay it.
    configs = {
        "one": {"seqs": 1, "step_one": .01, "step_full": .01, "context_build_s": .109, "context_release_s": .001},
        "four": {"seqs": 4, "step_one": .01, "step_full": .01, "context_build_s": .009, "context_release_s": .001},
    }
    agent = GgmlAgent(tmp_path, {"machine": "gpu", "gpu_layers": 999}, configs, "one", price_switches=True)
    for batch in range(12):
        for _ in range(4):
            agent.observe_request(1, 8, 3)
        assert agent.idle() is None
    forecast = agent.history[-1]["dream"]
    assert forecast["window_requests"] == 4
    assert math.isclose(forecast["switch_costs_s"]["four"]["enter"], .01)
    assert math.isclose(forecast["switch_costs_s"]["four"]["return"], .11)
    assert forecast["candidates"]["four"]["low"] < 0
    for _ in range(32):
        agent.observe_request(1, 8, 3)
    assert agent.idle() == "four"
    agent.switched("four", seconds=.08)
    restored = GgmlAgent(tmp_path, agent.binding, configs, "one", price_switches=True)
    assert restored.current == "one"  # restore the incumbent after an unconfirmed trial
    assert restored._switch_cost("one", "four") == .08
    assert math.isclose(restored._switch_cost("four", "one"), .11)
    pooled = GgmlAgent(tmp_path, agent.binding, configs, "one", shared_cap=16, price_switches=True)
    assert pooled.requests == restored.requests
    assert pooled._switch_cost("one", "four") is None
    assert pooled._switch_cost("four", "one") is None


def test_gpu_existing_unpriced_plans_retain_their_dream_and_unknown_costs(tmp_path):
    configs = {"one": {"seqs": 1, "step_one": .01, "step_full": .01},
               "four": {"seqs": 4, "step_one": .01, "step_full": .01}}
    agent = GgmlAgent(tmp_path, {"machine": "gpu", "gpu_layers": 999}, configs, "one", price_switches=True)
    for _ in range(48):
        agent.observe_request(1, 8, 3)
    assert agent.idle() == "four"
    forecast = agent.history[-1]["dream"]
    assert forecast["switch_costs_s"]["four"] == {"enter": None, "return": None}
    assert forecast["window_requests"] == 32
    agent.switched("four", seconds=0)
    assert agent._switch_cost("one", "four") is None
    agent.switched("one", seconds=.04)
    assert agent._switch_cost("four", "one") == .04
    assert agent._switch_cost("one", "four") is None

def test_product_gpu_uses_the_standard_window_with_measured_rebuild_costs(tmp_path):
    from types import SimpleNamespace

    from ironmule_product.ggml_bridge import GgmlBridge

    configs = {name: {"seqs": width, "step_one": .01, "step_full": .01,
                      "context_build_s": 10.0, "context_release_s": 1.0}
               for name, width in (("one", 1), ("four", 4))}
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine = SimpleNamespace(gpu_layers=999, seqs=1, settings={})
    bridge._gguf_sha256 = "a" * 64
    bridge._gate = {"agent": {"configs": configs, "incumbent": "one", "root": str(tmp_path)}}
    bridge._start_agent()
    agent = bridge._agent
    assert agent.status()["price_switches"] is False
    for batch in range(12):
        for _ in range(4):
            agent.observe_request(1, 8, 3)
        decision = agent.idle()
    assert decision == "four"
    forecast = agent.history[-1]["dream"]
    assert forecast["window_requests"] == 32 and "switch_costs_s" not in forecast
    agent.switched("four", seconds=.25)
    restored = GgmlAgent(tmp_path, agent.binding, configs, "one")
    assert restored.switch_seconds == {"one": {"four": .25}}
    challenger = GgmlAgent(tmp_path, agent.binding, configs, "one", price_switches=True)
    assert challenger.path != agent.path and challenger.requests == 0


def test_prior_blocks_match_computed_work_and_require_a_repeated_current_mix():
    from ironmule.ggml_agent import matching_windows

    size = 8
    document = [(0.2, 256, 12, 256)] * size
    followup = [(0.2, 256, 12, 8)] * size
    # Equal prompt lengths and arrivals, but most of the follow-up prefix is in the KV cache.
    history = followup * 3 + document + followup
    assert matching_windows(history, size) == []
    assert matching_windows(history + followup, size) == [5 * size, 4 * size, 2 * size, size, 0]
    assert matching_windows(followup * 8, size) == []  # stationary traffic uses the original sampler
    assert matching_windows(document + followup * 2, size) == []  # too few distinct recorded blocks
    assert matching_windows(history + document * 2, size) == []  # two new document blocks alone are insufficient


def test_dream_sampler_keeps_broad_replay_and_observes_legacy_checkpoint_rows():
    from ironmule.ggml_agent import matching_windows, windows, workload_profile

    size = 8
    quiet = [(1.0, 12, 1)] * size
    busy = [(0.002, 180, 32)] * size
    history = quiet * 4 + busy * 5 + quiet * 2
    matched = matching_windows(history, size)
    assert matched
    assert workload_profile(quiet) == (12, 12, 1, 1.0)
    sampled = windows(history, random.Random(31), count=160, size=size, matched=matched)
    recent = windows(history, random.Random(31), count=160, size=size)
    quiet_fraction = lambda rows: sum(all(job[1] == 12 for job in window) for window in rows) / len(rows)
    assert quiet_fraction(recent) < quiet_fraction(sampled) < 1
    assert len(sampled) == 160 and all(len(window) == size for window in sampled)
