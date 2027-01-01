"""Idle GGML decisions must be observable without generating a request or polling a serving lock."""
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from ironmule_product import width_monitor
from ironmule_product.ggml_bridge import GgmlBridge


def test_private_worker_snapshot_replaces_a_stale_response_without_blocking():
    """Use a real child and an anonymous descriptor, including a deliberately interrupted frame."""
    env = dict(os.environ)
    env[width_monitor.ENV] = "2"
    with width_monitor.channel(env, enabled=False) as (empty, descriptors):
        assert empty is None and not descriptors and width_monitor.ENV not in env
    with width_monitor.channel(env, enabled=True) as (reader, descriptors):
        assert len(descriptors) == 1
        assert width_monitor.latest(reader, None) is None
        assert os.fstat(descriptors[0]).st_nlink == 0
        child = subprocess.run([sys.executable, "-c", """
import os
from ironmule_product import width_monitor as monitor
view = monitor.attach()
assert monitor.ENV not in os.environ and view is not None
monitor.publish(view, {"requests": 5, "serving": "w16"})
monitor.publish(view, {"requests": 5, "serving": "w4"})
monitor.publish(view, {"requests": 5, "serving": "w8", "data": "x"*monitor.LIMIT})
"""], env=env, pass_fds=descriptors, timeout=10)
        assert not child.returncode
        old = {"requests": 5, "serving": "w16"}
        assert width_monitor.latest(reader, old) == {"requests": 5, "serving": "w4"}
        newer = {"requests": 6, "serving": "w16"}
        assert width_monitor.latest(reader, newer) == newer
        with pytest.raises(TypeError):
            reader[0] = 0  # parent is a read-only consumer
        pos = reader.find(b"w4")
        assert pos > 0
        os.pwrite(descriptors[0], b"w8", pos)
        assert width_monitor.latest(reader, old) == old
    # Another launch cannot see what the earlier worker published.
    with width_monitor.channel(env, enabled=True) as (fresh, descriptors):
        assert width_monitor.latest(fresh, None) is None


def test_idle_worker_snapshot_reaches_the_client_before_the_first_request(tmp_path, monkeypatch):
    from ironmule_product.backend import MLXWorkerClient
    from ironmule_product.types import ModelSpec

    spec = ModelSpec("local/test", "revision", str(tmp_path), 1)
    client = MLXWorkerClient(spec, execution_variant="current_engine", engine_configuration="ggml",
                             ggml_gguf="fixture.gguf", ggml_gate={"passes": True, "agent": {"configs": {}}},
                             startup_timeout=10)
    popen = subprocess.Popen

    def handshake(args, **kwargs):
        body = """
import sys, json
from ironmule_product import width_monitor
view = width_monitor.attach()
assert view is not None
width_monitor.publish(view, {"serving": "w4", "requests": 90, "context": "recovering"})
print(json.dumps({"type":"ready", "protocol_version":2, "model_id":"local/test", "revision":"revision",
                  "device":"cpu", "stop_handling":"parent", "execution_variant":"current_engine"}), flush=True)
sys.stdin.readline()
"""
        return popen([sys.executable, "-c", body], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", handshake)
    try:
        client.start()
        with monkeypatch.context() as patches:
            patches.setattr(client, "_lock", object())  # no RPC or wait for the inference lock
            assert client.ggml_agent_status == {"requests": 90, "serving": "w4", "context": "recovering"}
    finally:
        client.close()
    assert client.ggml_agent_status is None and client._width_snapshot is None


def test_status_is_optional_and_rejects_unrelated_descriptors(tmp_path, monkeypatch):
    file = tmp_path / "not-the-channel"
    file.write_bytes(b"untouched")
    with file.open("r+b") as unrelated:
        monkeypatch.setenv(width_monitor.ENV, str(unrelated.fileno()))
        assert width_monitor.attach() is None
        assert unrelated.read() == b"untouched"
    monkeypatch.setattr(width_monitor.tempfile, "TemporaryFile", lambda: (_ for _ in ()).throw(OSError()))
    with width_monitor.channel({}, enabled=True) as (empty, descriptors):
        assert empty is None and not descriptors
    assert width_monitor.latest(None, {"requests": 3}) == {"requests": 3}


def test_full_device_disables_monitor_before_mapping(monkeypatch):
    env = {}
    monkeypatch.setattr(os, "pwrite", lambda *_: 0)
    with width_monitor.channel(env, enabled=True) as (view, descriptors):
        assert view is None and not descriptors and not env


def test_idle_decision_is_published_without_a_followup_request(monkeypatch):
    """One already-restored window cannot prompt a new switch before fresh demand."""
    api = GgmlBridge.__new__(GgmlBridge)
    api._run_lock = threading.Lock()
    api._last_run = 0
    api._agent = SimpleNamespace(requests=70, current="w4", pending_switch=None)
    api._agent.trial = api._agent.recovery = None
    api._activation_requests = 70
    api._agent.status = lambda: {"requests": api._agent.requests, "serving": api._agent.current}
    api._engine = SimpleNamespace(pilot=None)
    api._arrival_epoch = 0
    api._admission = None
    api._width_channel = object()
    seen, attempts = [], []
    monkeypatch.setattr(width_monitor, "publish", lambda _, row: seen.append(json.loads(json.dumps(row))))

    def tick(delay):
        attempts.append(delay)
        if len(attempts) == 2:
            assert not seen
            api._agent.requests += 1
        return len(attempts) > 3

    api._stop = SimpleNamespace(wait=tick)
    api._agent.idle = lambda: "w8"

    def activate(name, **_):
        api._agent.current = name
        return True

    api._switch = activate
    api._idle_loop()
    assert seen[-1]["requests"] == 71 and seen[-1]["serving"] == "w8"
    assert all(snapshot["requests"] == 71 for snapshot in seen)
