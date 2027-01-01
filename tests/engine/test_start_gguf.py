"""Local launch and worker settings, with no model, accelerator or browser needed."""
import queue
from types import SimpleNamespace

import pytest

from ironmule import ggml_engine
from ironmule_product import backend, cli, http_server, placement, placement_devices
from ironmule_product.live_view import runtime
from ironmule_product.state import ProductStore


@pytest.mark.parametrize("flags,agent,switches,browser,selection", [
    ([], False, False, True, None),
    (["--agent", "on"], True, True, True, "adaptive"),
    (["--placement", "auto", "--no-browser"], True, True, False, "adaptive"),
    (["--placement", "auto", "--agent", "off"], False, False, True, None),
    (["--agent", "on", "--no-browser"], True, False, False, "disabled"),
    (["--agent", "on", "--no-browser"], True, False, False, "fixed"),
    (["--agent", "on", "--no-browser"], True, False, False, "no_alternative"),
    (["--learning", "active", "--no-browser"], False, False, False, None),
    (["--agent", "off", "--learning", "paused"], False, False, True, None),
])
def test_gguf_chat_uses_qualified_worker_and_actual_bound_port(tmp_path, monkeypatch, capsys,
                                                               flags, agent, switches, browser, selection):
    gguf = tmp_path / "chat model.gguf"
    gguf.write_bytes(b"fixture")
    store = ProductStore(tmp_path / "state")
    auto = "--placement" in flags
    if auto:
        store.setup("server")
        previous = store.set_request_timeout(180)
    monkeypatch.setattr(cli, "_cpu_only", lambda: True)
    monkeypatch.setattr(cli, "inventory_rows", lambda: pytest.fail("no MLX inventory"))
    monkeypatch.setattr(cli, "models", lambda *args: pytest.fail("no downloads"))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail(prompt))
    for key in ("IRONMULE_PILOT_LEARN", "IRONMULE_GGML_SEQS", "IRONMULE_GGML_AGENT", "IRONMULE_KG_LIB"):
        monkeypatch.delenv(key, raising=False)
    if selection == "disabled":
        monkeypatch.setenv("IRONMULE_GGML_AGENT", "0")
    if selection == "fixed":
        monkeypatch.setenv("IRONMULE_GGML_SEQS", "3")
    monkeypatch.setattr(ggml_engine, "available", lambda: None)
    monkeypatch.setattr(ggml_engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(ggml_engine, "gate", lambda *args, **kwargs: {"passes": True})
    steps = {"4": 0.1} if selection == "no_alternative" else {"4": 0.1, "8": 0.25}
    monkeypatch.setattr(ggml_engine, "choose_sequences", lambda *args, **kwargs: {
        "seq_ctx": 512, "sequences": 4, "step_s": steps})
    pinned, launches, ports, learning = [], [], [], []

    def attach(store, service, spec, args):
        assert spec.snapshot_path == str(gguf)
        assert args.agent == "off" and args.placement == "reference"
        assert len(launches) == 1 and launches[0]["ggml_gate"]["passes"]
        learning.append(args.learning)

    monkeypatch.setattr(cli, "_live_learning", attach)

    def measure(device, *args):
        pinned.append(device)
        return cli._local_ggml_options(*args)

    def worker(spec, **options):
        assert spec.snapshot_path == str(gguf)
        launches.append(options)
        return SimpleNamespace(start=lambda: None, close=lambda: None, ready=True, device="cpu", **options)

    monkeypatch.setattr(placement_devices, "candidates", lambda *_: ["cpu"])
    monkeypatch.setattr(cli, "_pinned_ggml_options", measure)
    monkeypatch.setattr(placement, "Placement", lambda *_: None)
    monkeypatch.setattr(backend, "MLXWorkerClient", worker)
    def inspect_server(server, **_):
        ports.append(server.server_address[1])
        first = getattr(server.service, "shards", [server.service])[0]
        assert first.health()["ggml"].get("width_selection") == selection
        if selection == "fixed":
            assert "IRONMULE_GGML_SEQS" in runtime(first)["width_selection"]
        if selection == "no_alternative":
            assert "eligible" in runtime(first)["width_selection"]

    monkeypatch.setattr(http_server.ThreadingHTTPServer, "serve_forever", inspect_server)
    opened = queue.Queue()
    monkeypatch.setattr("webbrowser.open", opened.put)
    assert cli.start(["--state-dir", str(store.root), "--gguf", str(gguf), "--port", "0", *flags]) == 0
    assert pinned == (["cpu"] if auto else [])
    assert len(launches) == 1
    assert learning == ([flags[flags.index("--learning") + 1]] if "--learning" in flags else [])
    assert launches[0]["thinking"] is False
    gate = launches[0]["ggml_gate"]
    assert gate["passes"] and launches[0]["engine_configuration"] == "ggml"
    assert ("agent" in gate) == switches
    assert launches[0]["ggml_sequences"] == (3 if selection == "fixed" else 8 if switches else 4)
    assert ("admission_state_root" in gate) == ("pilot_state_root" in gate) == agent
    assert not store.models()
    if auto:
        assert store.settings() == previous
    else:
        assert store.settings()["request_timeout_s"] == cli.CPU_REQUEST_TIMEOUT_S
    assert len(ports) == 1 and ports[0] > 0
    url = f"http://127.0.0.1:{ports[0]}/"
    output = capsys.readouterr()
    assert url in output.out and f"Live monitor at {url}live" in output.out
    assert "Checking GGUF answer quality" in output.err
    assert ("Checking parallel request capacity" in output.err) == (selection != "fixed")
    if agent:
        assert f'"width_selection": "{selection}"' in output.out
    if selection == "fixed":
        assert "IRONMULE_GGML_SEQS" in output.out and "measured width" not in output.out
    if browser:
        assert opened.get(timeout=2) == url
    assert opened.empty()


def test_missing_timings_and_stream_constraints_are_not_measured_switches(monkeypatch):
    monkeypatch.delenv("IRONMULE_GGML_AGENT", raising=False)
    gate = {"sequences": {"sequences": 1, "reason": "unavailable on this device"}}
    assert cli._ggml_width_selection(gate) == "no_timings"
    gate["sequences"]["step_s"] = {"8": 0.1, "16": 0.2}
    gate["streams_serving"] = {"streams": 8}
    assert cli._ggml_width_selection(gate) == "streams"


@pytest.mark.parametrize("flags", [
    ["--placement", "auto"], ["--port", "-1"], ["--gguf", "x", "--model", "m"],
    ["--gguf", "x", "--chat-reuse"], ["--gguf", "x", "--engine", "reference"],
    ["--gguf", "x", "--learning", "active", "--agent", "on"],
    ["--gguf", "x", "--learning", "paused", "--placement", "auto", "--agent", "off"],
    ["--agent", "on", "--learning", "active"],
])
def test_invalid_chat_options_fail_before_setup_or_download(tmp_path, flags):
    state = tmp_path / "state"
    with pytest.raises(SystemExit) as exc:
        cli.start(["--state-dir", str(state), *flags])
    assert exc.value.code == 2 and not state.exists()


def test_missing_local_file_never_triggers_a_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "models", lambda *args: pytest.fail("no downloads"))
    assert cli.dispatch("start", ["--state-dir", str(tmp_path / "state"), "--gguf",
                                   str(tmp_path / "missing.gguf"), "--yes"]) == 1
    assert "--gguf must name a local file" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--learning", "active"]])
def test_gguf_gate_failure_never_announces_chat(tmp_path, monkeypatch, capsys, extra):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"fixture")
    monkeypatch.setattr(ggml_engine, "available", lambda: None)
    monkeypatch.setattr(ggml_engine, "gpu_layers", lambda: 0)
    monkeypatch.setattr(ggml_engine, "gate", lambda *args, **kwargs: {"passes": False})
    monkeypatch.setattr(backend, "MLXWorkerClient", lambda *args, **kwargs: pytest.fail("unqualified"))
    monkeypatch.setattr(cli, "_live_learning", lambda *_: pytest.fail("unqualified learner"))
    assert cli.dispatch("start", ["--state-dir", str(tmp_path / "state"), "--gguf", str(gguf), *extra]) == 1
    output = capsys.readouterr()
    assert "did not pass the quality gate" in output.err and "Chat ready" not in output.out
    assert "Checking GGUF answer quality" in output.err and "Live monitor at" not in output.out
    assert "Checking parallel request capacity" not in output.err

def test_gpu_chat_keeps_the_gguf_template_default(tmp_path, monkeypatch):
    gguf = tmp_path / "chat.gguf"
    gguf.write_bytes(b"fixture")
    monkeypatch.setattr(cli, "_cpu_only", lambda: False)
    command = []
    def launch(argv, **kwargs):
        command.extend(argv)
        return 0
    monkeypatch.setattr(cli, "serve", launch)
    assert cli.start(["--state-dir", str(tmp_path / "state"), "--gguf", str(gguf), "--no-browser"]) == 0
    assert "--gguf" in command and "--no-thinking" not in command
