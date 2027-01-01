"""Real CLI/process checks; these do not assert model or GPU performance."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_inventory_empty_explicit_root(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "ironmule_cli", "models", "list", "--json",
         "--family", "gemma", "--cache-root", str(tmp_path / "empty")],
        cwd=ROOT, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["models"] == []
    assert report["models_loaded"] is False
    assert report["hardware_qualified"] is False


def test_inventory_never_imports_inference_dependencies(tmp_path):
    # An import prohibition checks dependency isolation. No inference backend is
    # substituted, and no output here is evidence about GPU/model behaviour.
    script = """
import sys
class DenyInferenceImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlx', 'mlx_lm', 'numpy', 'huggingface_hub', 'ironmule'}:
            raise AssertionError('inventory imported an inference dependency: ' + fullname)
sys.meta_path.insert(0, DenyInferenceImports())
import ironmule_cli
raise SystemExit(ironmule_cli.main(['models', 'list', '--json', '--cache-root', sys.argv[1]]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], cwd=ROOT,
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["models"] == []


def test_inventory_help_explains_no_model_load():
    result = subprocess.run(
        [sys.executable, "-m", "ironmule_cli", "models", "list", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "without loading models" in result.stdout
    assert "--cache-root" in result.stdout


def test_doctor_help_exposes_json_without_probing():
    result = subprocess.run(
        [sys.executable, "-m", "ironmule_cli", "doctor", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--json" in result.stdout


def test_start_downloads_nothing_when_the_user_declines(tmp_path, monkeypatch, capsys):
    import ironmule_product.cli as product_cli

    monkeypatch.setattr(product_cli, "inventory_rows", lambda roots=None: [])
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    monkeypatch.setattr(product_cli, "serve", lambda _argv: pytest.fail("must not serve"))
    monkeypatch.setattr(product_cli, "models", lambda *_args: pytest.fail("must not download or register"))
    assert product_cli.start(["--state-dir", str(tmp_path / "state")]) == 1
    assert "nothing downloaded" in capsys.readouterr().err


def test_serve_refuses_a_numeric_plan_on_the_ironmule_engine(tmp_path, capsys):
    import ironmule_product.cli as product_cli

    with pytest.raises(SystemExit):
        product_cli.serve(["--model", "m", "--engine", "ironmule", "--compute-dtype", "native",
                           "--state-dir", str(tmp_path)])
    assert "--compute-dtype runs on the stock engine only" in capsys.readouterr().err
@pytest.mark.parametrize("cpu_only, answer, expected", [
    (False, None, ["--model", "mlx-community/gemma-3-4b-it-4bit"]),
    (True, "y", ["--model", "mlx-community/Qwen3-0.6B-4bit", "--no-thinking", "--compute-dtype", "dequantize"]),
    (True, "n", ["--model", "mlx-community/Qwen3-0.6B-4bit", "--no-thinking"]),
])
def test_start_without_a_gpu_picks_a_small_model_and_asks_before_dequantize(
        tmp_path, monkeypatch, cpu_only, answer, expected):
    import ironmule_product.cli as product_cli

    served, asked = [], []
    monkeypatch.setattr(product_cli, "_cpu_only", lambda: cpu_only)
    monkeypatch.setattr(product_cli, "inventory_rows", lambda roots=None: [
        {"model_id": model, "status": "available"} for model in (product_cli.DEFAULT_MODEL, product_cli.CPU_MODEL)])
    monkeypatch.setattr(product_cli, "models", lambda *_args: None)
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or answer)
    monkeypatch.setattr(product_cli, "serve", lambda argv, *, on_ready: served.append(argv) or 0)
    assert product_cli.start(["--no-browser", "--state-dir", str(tmp_path / "state")]) == 0
    argv = served[0][:served[0].index("--state-dir")]
    assert [a for a in argv if a not in ("--port", "8080")] == expected
    assert len(asked) == (1 if cpu_only else 0)  # a GPU machine's start is unchanged
    from ironmule_product.state import ProductStore
    timeout = ProductStore(tmp_path / "state").settings()["request_timeout_s"]
    assert timeout == (product_cli.CPU_REQUEST_TIMEOUT_S if cpu_only else 120)


@pytest.mark.parametrize("filename", ["settings.json", "models.json"])
def test_start_explains_damaged_state_before_downloading_or_serving(tmp_path, filename, monkeypatch, capsys):
    from ironmule_product import cli
    from ironmule_product.state import ProductStore

    root = tmp_path / "state"
    store = ProductStore(root)
    store.setup("server", request_timeout_s=173)
    store.set_optimization_paused(True)
    path = root / filename
    path.write_text("null")
    before = {p: p.read_bytes() for p in root.glob("*.json")}
    monkeypatch.setattr(cli, "_start_mlx", lambda *args: pytest.fail("model processing started"))
    assert cli.dispatch("start", ["--state-dir", str(root), "--no-browser"]) == 1
    message = capsys.readouterr().err
    assert filename in message and "invalid" in message and "Traceback" not in message
    assert before == {p: p.read_bytes() for p in root.glob("*.json")}


def test_the_dense_engine_gets_its_configuration_and_time_to_probe_its_kernels():
    import ironmule_product.cli as product_cli
    from ironmule_product.backend import DEFAULT_TIMEOUT, DENSE_STARTUP_TIMEOUT, MLXWorkerClient
    from ironmule_product.types import ModelSpec

    assert product_cli._engine_options("dense") == {"engine_configuration": "dense_stacked",
                                                    "startup_timeout": DENSE_STARTUP_TIMEOUT}
    assert product_cli._engine_options("rust2") == {"engine_configuration": "rust2"}
    assert product_cli._engine_options("tuned") == product_cli._engine_options("reference") == {}
    spec = ModelSpec("local/test", "revision", "/models/test", 1)
    client = MLXWorkerClient(spec, execution_variant="current_engine", **product_cli._engine_options("dense"))
    assert client.startup_timeout == DENSE_STARTUP_TIMEOUT > DEFAULT_TIMEOUT
    assert client.dense_width is None


def test_the_agents_width_reaches_the_stacked_worker_and_nothing_else(tmp_path, monkeypatch):
    """AG5: the width the agent measured best goes to the dense worker as `--dense-width`; it is refused outside
    the dense configuration and outside 1-8, before any process starts."""
    import subprocess

    import pytest

    import ironmule_product.cli as product_cli
    from ironmule_product import engine_bridge
    from ironmule_product.backend import MLXWorkerClient
    from ironmule_product.types import ModelSpec

    options = product_cli._engine_options("dense", 6)
    assert options["dense_width"] == 6 and options["engine_configuration"] == "dense_stacked"
    assert product_cli._engine_options("dense", None) == product_cli._engine_options("dense")
    spec = ModelSpec("local/test", "revision", "/models/test", 1)
    client = MLXWorkerClient(spec, execution_variant="current_engine", **options)
    seen = []

    class Stop(Exception):
        pass

    def popen(arguments, **_):
        seen.append(list(arguments))
        raise Stop

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(Exception):
        client.start()
    assert seen and seen[0][seen[0].index("--dense-width") + 1] == "6"
    for bad in (0, 9, True, "6"):
        with pytest.raises(ValueError):
            MLXWorkerClient(spec, execution_variant="current_engine", engine_configuration="dense_stacked",
                            dense_width=bad)
    with pytest.raises(ValueError):
        MLXWorkerClient(spec, execution_variant="current_engine", dense_width=6)  # not the dense configuration
    assert engine_bridge.dense_width(None) == 8 and engine_bridge.dense_width(6) == 6
    with pytest.raises(ValueError):
        engine_bridge.dense_width(9)


def test_kg3_serve_takes_one_kv_stream_per_request_on_a_gpu_only_where_its_gate_passed(monkeypatch):
    from ironmule_product.cli import _ggml_streams

    streams = {"settings": {"flash_attn": True, "kv_unified": False, "kv_f32": False}, "ratio": 1.001,
               "interval": [0.999, 1.003], "passes": True}
    checked = {"settings": {"flash_attn": False, "kv_unified": False, "kv_f32": False}, "streams": streams}
    monkeypatch.delenv("IRONMULE_GGML_STREAMS", raising=False)
    chosen = _ggml_streams(checked, gpu=True)
    assert chosen["settings"] == streams["settings"] and chosen["streams_serving"]["ratio"] == 1.001
    assert _ggml_streams(checked, gpu=False) is checked  # a CPU keeps its own choice (the shared pool, FA1u)
    assert _ggml_streams({**checked, "streams": {**streams, "passes": False}}, gpu=True)["settings"] == checked["settings"]
    assert "streams_serving" not in _ggml_streams({"settings": {}}, gpu=True)  # a gate stored before KG3
    monkeypatch.setenv("IRONMULE_GGML_STREAMS", "0")
    assert _ggml_streams(checked, gpu=True) is checked


def test_kg3_streams_need_at_least_sixteen_sequences():
    from ironmule_product.cli import STREAMS_MIN

    assert STREAMS_MIN == 16  # with 8, a T4 served 32 requests at 261 tok/s against the pool's 430 (cap 16)
