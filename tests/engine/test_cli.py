"""Focused tests for the dependency-light CLI and package metadata."""

from __future__ import annotations

import os
import subprocess
import sys
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import ironmule_cli as cli
from ironmule import model_identity


def test_failed_optional_probe_isolated_from_parent_import_state(monkeypatch):
    calls = []

    def failed_probe(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=1, stdout="", stderr="transformers import failed")

    monkeypatch.setattr(cli.subprocess, "run", failed_probe)
    parent_calls = []
    sentinel = object()
    monkeypatch.setattr(
        cli.importlib, "import_module",
        lambda name: (parent_calls.append(name), sentinel)[1],
    )

    ok, _version, detail = cli._load_optional("mlx_lm", "mlx-lm")
    assert not ok and "isolated probe failed" in detail
    assert calls and calls[0][0][0] == sys.executable
    # A subsequent parent import remains usable; the failed child cannot poison it.
    assert cli.importlib.import_module("safe_parent_module") is sentinel
    assert parent_calls == ["safe_parent_module"]


def test_doctor_reports_missing_prerequisites_without_runtime_import(monkeypatch, capsys):
    # No installed backend in this scenario. Probe the accelerator hinted at by the driver.
    from importlib import metadata
    version = metadata.version

    def missing(name):
        if name in {"mlx-cpu", "mlx-cuda-12", "mlx-cuda-13"}:
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, "version", missing)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli, "_probe_gpu", lambda backend: (False, f"{backend} unavailable"))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    assert cli.main(["doctor"]) == 1
    output = capsys.readouterr().out
    assert "MLX CUDA device" in output and "Apple Silicon architecture" not in output
    # Without an NVIDIA driver, Linux checks MLX's CPU device instead (CPU4).
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert cli.main(["doctor"]) == 1
    assert "MLX CPU device" in capsys.readouterr().out
    assert "MLX" in output and "MLX-LM" in output
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    cli.main(["doctor"])
    output = capsys.readouterr().out
    assert "Apple Silicon architecture" in output and "MLX Metal device" in output


@pytest.mark.parametrize("build,driver,expected", [
    ("mlx-cpu", True, "CPU"), ("mlx-cpu", False, "CPU"),
    ("mlx-cuda-12", False, "CUDA"), ("mlx-cuda-13", True, "CUDA"),
])
def test_doctor_and_start_use_installed_linux_engine_even_if_driver_hint_disagrees(
        monkeypatch, build, driver, expected):
    from importlib import metadata
    from ironmule_product import cli as product

    def installed(name):
        if name == build:
            return "0.32.5"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", installed)
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("shutil.which", lambda name: "/bin/nvidia-smi" if driver else None)
    monkeypatch.setattr("ironmule_devices.host_accelerators", list)
    monkeypatch.setattr(cli, "_load_optional", lambda *args: (True, "fixture", "loaded"))
    calls = []
    monkeypatch.setattr(cli, "_probe_gpu", lambda backend: (calls.append(backend) or False, "no device"))
    checks = cli._doctor_checks()
    assert calls == [expected] and any(k == f"MLX {expected} device" and not ok for k, ok, _ in checks)
    assert product._cpu_only() == (expected == "CPU")


def test_benchmark_dispatch_preserves_arguments(monkeypatch):
    captured = {}

    def fake(args):
        captured["args"] = args
        return 7

    monkeypatch.setattr(cli, "_run_benchmark", fake)
    assert cli.main(["benchmark", "--requests", "2", "--max-tokens", "3"]) == 7
    assert captured["args"] == ["--requests", "2", "--max-tokens", "3"]


def test_tune_dispatch_preserves_existing_options_including_show(monkeypatch):
    captured = {}

    def fake(args):
        captured["args"] = args
        return 4

    monkeypatch.setattr(cli, "_load_tune", lambda: SimpleNamespace(main=fake))
    assert cli.main(["tune", "--show", "--model", "local-model"]) == 4
    assert captured["args"] == ["--show", "--model", "local-model"]


def test_load_tune_requests_the_submodule_not_reexported_function(monkeypatch):
    module = SimpleNamespace(main=lambda _args: 0, DEFAULT_MODEL="model")
    requested = []
    monkeypatch.setattr(
        cli.importlib, "import_module",
        lambda name: (requested.append(name), module)[1],
    )
    assert cli._load_tune() is module
    assert requested == ["ironmule.tune"]


def test_revalidate_is_a_lazy_alias_with_explicit_arguments(monkeypatch, capsys):
    captured = {}

    def fake(*, model_id, max_tokens):
        captured.update(model_id=model_id, max_tokens=max_tokens)
        return {"verdict": "no_profile"}

    monkeypatch.setattr(
        cli, "_load_tune",
        lambda: SimpleNamespace(DEFAULT_MODEL="default-model", revalidate=fake),
    )
    assert cli.main(["revalidate", "--model", "local-model", "--max-tokens", "17"]) == 0
    assert captured == {"model_id": "local-model", "max_tokens": 17}
    assert '"verdict": "no_profile"' in capsys.readouterr().out


def test_status_reports_existing_profile_state_without_loading_a_model(monkeypatch, capsys):
    calls = []

    def fake_profile(model, *, require_compatible):
        calls.append((model, require_compatible))
        return {"model_id": model} if not require_compatible else None

    monkeypatch.setattr(
        cli, "_load_tune",
        lambda: SimpleNamespace(
            DEFAULT_MODEL="default-model", fingerprint=lambda: "hw-test",
            load_profile=fake_profile, PROFILES=Path("/tmp/profiles.json"),
        ),
    )
    assert cli.main(["status", "--model", "local-model"]) == 0
    output = capsys.readouterr().out
    assert '"profile_status": "stale"' in output
    assert '"hardware_fingerprint": "hw-test"' in output
    assert calls == [("local-model", False), ("local-model", True)]


def test_help_lists_only_implemented_cli_commands(capsys):
    """The usage line, the description list and the dispatcher must name one set.

    This used to pin the usage line as a literal string, which says nothing about whether
    the commands in it exist and breaks on every addition without checking the thing the
    test is named after. Adding `plans` is what showed that up: the literal failed while
    the command worked.
    """
    import re

    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    usage = set(re.search(r"usage: ironmule \{([^}]+)\}", output).group(1).split("|"))
    described = set(re.findall(r"^  ([\w-]+)\s{2,}\S", output, flags=re.MULTILINE))
    assert usage == described, f"usage and description disagree: {usage ^ described}"
    # Every listed name must appear as a literal inside `_dispatch`, which is the only
    # place a command becomes reachable. Read from the AST rather than by grepping text,
    # so the tuple form `command in ("setup", "serve", "optimize")` counts too.
    import ast

    tree = ast.parse((Path(__file__).resolve().parents[2] / "ironmule_cli.py").read_text())
    dispatch = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "_dispatch")
    literals = {node.value for node in ast.walk(dispatch)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert usage <= literals, f"listed but never dispatched: {sorted(usage - literals)}"
    assert "\n  cache " not in output, "a command that was removed must not linger in help"


def test_cache_scan_imports_huggingface_hub_only_when_called(monkeypatch):
    """`ironmule --help` must not pay for the cache inspector."""
    import sys as _sys

    monkeypatch.delitem(_sys.modules, "huggingface_hub", raising=False)
    assert "huggingface_hub" not in _sys.modules
    model_identity.scan_local_cache()
    assert "huggingface_hub" in _sys.modules


def test_cache_scan_reads_a_missing_cache_directory_as_empty(monkeypatch):
    """A machine that never downloaded a model has no cache dir; that is not an error."""
    import huggingface_hub
    from huggingface_hub.utils import CacheNotFound

    def absent(*_args, **_kwargs):
        raise CacheNotFound("Cache directory not found", cache_dir=Path("/nope"))

    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", absent)
    cache = model_identity.scan_local_cache()
    assert list(cache.repos) == []
    assert list(cache.warnings) == []


def test_models_on_a_machine_without_any_cache(tmp_path):
    """End to end: the first command a new user runs must not raise a traceback."""
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "nothing-here"),
        "HF_HUB_CACHE": str(tmp_path / "nothing-here" / "hub"),
    }
    done = subprocess.run(
        [sys.executable, "-m", "ironmule_cli", "models"],
        cwd=Path(__file__).resolve().parents[2],
        env=env, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr
    assert json.loads(done.stdout) == {"models": [], "warnings": []}


def test_models_filters_models_and_sorts_revisions_without_download(monkeypatch, capsys):
    scanned = []
    revisions = [
        SimpleNamespace(commit_hash="b", snapshot_path="/cache/b", size_on_disk=2, last_modified=2.0),
        SimpleNamespace(commit_hash="a", snapshot_path="/cache/a", size_on_disk=1, last_modified=1.0),
    ]
    repos = [
        SimpleNamespace(repo_id="z/model", repo_type="model", revisions=revisions,
                         size_on_disk=3, last_modified=3.0),
        SimpleNamespace(repo_id="ignored/data", repo_type="dataset", revisions=[],
                         size_on_disk=9, last_modified=9.0),
        SimpleNamespace(repo_id="a/model", repo_type="model", revisions=[],
                         size_on_disk=0, last_modified=None),
    ]

    class Warning:
        def __str__(self):
            return "cache warning"

    def scan_cache_dir():
        scanned.append(True)
        return SimpleNamespace(repos=repos, warnings=[Warning()])

    monkeypatch.setattr(model_identity, "scan_local_cache", scan_cache_dir)
    assert cli.main(["models", "--model", "z/model"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert scanned == [True]
    assert [entry["repo_id"] for entry in payload["models"]] == ["z/model"]
    assert [entry["commit_hash"] for entry in payload["models"][0]["revisions"]] == ["a", "b"]
    assert payload["warnings"] == ["cache warning"]


def test_models_empty_cache_is_deterministic(monkeypatch, capsys):
    monkeypatch.setattr(
        model_identity, "scan_local_cache",
        lambda: SimpleNamespace(repos=[], warnings=[]),
    )
    assert cli.main(["models"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": [], "warnings": []}


def test_models_reports_missing_huggingface_dependency(monkeypatch, capsys):
    error = ModuleNotFoundError("No module named 'huggingface_hub'")
    error.name = "huggingface_hub"
    monkeypatch.setattr(model_identity, "scan_local_cache", lambda: (_ for _ in ()).throw(error))
    assert cli._run_models([]) == 1
    assert "huggingface_hub" in capsys.readouterr().err


def test_models_does_not_swallow_unrelated_import_error(monkeypatch):
    error = ImportError("broken cache inspector")
    monkeypatch.setattr(model_identity, "scan_local_cache", lambda: (_ for _ in ()).throw(error))
    with pytest.raises(ImportError, match="broken cache inspector"):
        cli._run_models([])


def test_tune_reports_missing_runtime_dependencies(monkeypatch, capsys):
    error = ModuleNotFoundError("No module named 'mlx_lm'")
    error.name = "mlx_lm"
    monkeypatch.setattr(cli, "_load_tune", lambda: (_ for _ in ()).throw(error))
    assert cli._run_tune(["--show"]) == 1
    assert "ironmule doctor" in capsys.readouterr().err


@pytest.mark.parametrize("failure_during", [False, True])
def test_benchmark_reports_missing_mlx_lm(monkeypatch, capsys, failure_during):
    error = ModuleNotFoundError("No module named 'mlx_lm'")
    error.name = "mlx_lm"
    if failure_during:
        def fake_benchmark(_args):
            raise error

        monkeypatch.setattr(cli, "_load_benchmark", lambda: fake_benchmark)
    else:
        monkeypatch.setattr(cli, "_load_benchmark", lambda: (_ for _ in ()).throw(error))

    assert cli._run_benchmark([]) == 1
    assert "ironmule doctor" in capsys.readouterr().err


def test_benchmark_does_not_swallow_unrelated_import_error(monkeypatch):
    error = ImportError("broken benchmark implementation")
    monkeypatch.setattr(cli, "_load_benchmark", lambda: (_ for _ in ()).throw(error))
    with pytest.raises(ImportError, match="broken benchmark"):
        cli._run_benchmark([])


def test_info_is_available_from_source_checkout(capsys):
    assert cli.main(["info"]) == 0
    output = capsys.readouterr().out
    assert "IronMule" in output
    assert "Measured, not assumed." in output
    for label in ("GGUF", "MLX", "Linux CPU", "NVIDIA CUDA", "Apple Silicon"):
        assert label in output and label in cli._banner()


def test_cli_can_be_imported_without_mlx():
    result = subprocess.run(
        [sys.executable, "-c", "import ironmule_cli; print('cli ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pyproject_metadata_and_entry_point():
    tomllib = pytest.importorskip("tomllib")
    metadata = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    assert metadata["requires-python"] == ">=3.10"
    assert metadata["urls"]["Documentation"].endswith("/docs/RUNTIME.md")
    assert {"mlx", "local-llm", "ttft"}.issubset(metadata["keywords"])
    assert metadata["scripts"]["ironmule"] == "ironmule_cli:main"
    assert not any("License ::" in classifier for classifier in metadata["classifiers"])


def test_help_and_doctor_survive_a_broken_mlx_install(tmp_path):
    """`doctor` diagnoses a broken MLX install, so it must not import MLX to start."""
    script = (
        "import sys\n"
        "for name in ('mlx', 'mlx.core', 'mlx_lm', 'ironmule'):\n"
        "    sys.modules[name] = None\n"
        "import ironmule_cli\n"
        "assert ironmule_cli.main(['--help']) == 0\n"
        "assert ironmule_cli.main(['--version']) == 0\n"
        "assert ironmule_cli.main(['-V']) == 0\n"
        "assert all(sys.modules[n] is None for n in ('mlx', 'mlx.core', 'mlx_lm', 'ironmule'))\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "ok" in done.stdout


def test_version_info_and_doctor_describe_the_running_checkout_not_a_shadowed_wheel(monkeypatch, capsys):
    from ironmule._version import __version__

    monkeypatch.setattr(cli.metadata, "version", lambda name: "0.0.0+old")
    monkeypatch.setattr(cli, "_doctor_checks", lambda: [("MLX", False, "missing")])
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"IronMule {__version__}\n"
    assert cli.main(["info"]) == 0
    assert capsys.readouterr().out.startswith(f"IronMule {__version__}\n")
    assert cli.main(["doctor", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["version"] == __version__ and not report["ready"]
    assert cli.main(["--version", "start"]) == 2 and "usage" in capsys.readouterr().err


@pytest.mark.parametrize("system,arch,gpu,expected", [
    ("Linux", "x86_64", False, "ironmule[cpu]"), ("Linux", "x86_64", True, "ironmule[cuda]"),
    ("Darwin", "arm64", False, "ironmule")])
def test_installer_refreshes_project_and_checks_the_actual_executable(tmp_path, system, arch, gpu, expected):
    # No network or real installation. A stale tool shadows the uv bin directory.
    commands, tools = tmp_path / "commands", tmp_path / "tool bin"
    commands.mkdir()
    tools.mkdir()

    def script(path, body):
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o700)

    script(commands / "uname", f'case "$1" in -s) echo {system};; -m) echo {arch};; esac')
    if gpu:
        script(commands / "timeout", 'test "$1 $2 $3" = "-k 2 5" && shift 3 && exec "$@"')
        script(commands / "nvidia-smi", 'test "$1" = --query-gpu=index && echo 0')
    script(commands / "ironmule", "exit 18")
    script(commands / "uv", '''
case "$1 $2" in
  "tool dir") test "$3" = --bin && echo "$TOOLS" ;;
  "tool install") printf '%s\\n' "$@" > "$LOG" ;;
  *) exit 5 ;;
esac''')
    script(tools / "ironmule", 'test "$1" = --version && echo "New version"')
    source = "file:///local%20wheel/test.whl"
    log = tmp_path / "install.log"
    result = subprocess.run(["/bin/sh", str(Path(__file__).resolve().parents[2] / "install.sh")],
                            cwd=tmp_path, env={"PATH": str(commands), "TOOLS": str(tools), "LOG": str(log),
                                               "HOME": str(tmp_path), "IRONMULE_SOURCE": source},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == ["tool", "install", "--force", "--refresh-package", "ironmule",
                                            "--python", "3.12", f"{expected} @ {source}"]
    assert "New version" in result.stdout and str(tools / "ironmule") in result.stdout
    assert "comes first on PATH" in result.stderr
    result = subprocess.run(["/bin/sh", str(Path(__file__).resolve().parents[2] / "install.sh")],
                            cwd=tmp_path, env={"PATH": str(commands), "TOOLS": str(tools), "LOG": str(log),
                                               "HOME": str(tmp_path), "IRONMULE_SOURCE": source, "UV_OFFLINE": "1"},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0 and "--refresh-package" not in log.read_text().splitlines()


@pytest.mark.parametrize("probe,extra,expected,query", [
    ("exit 9", {}, "cpu", True),
    ("echo 'No devices were found'", {}, "cpu", True),
    ("echo 0; exit 1", {}, "cpu", True),
    ("echo 0; echo 1", {}, "cuda", True),
    ("echo 0", {"CUDA_VISIBLE_DEVICES": ""}, "cpu", False),
    ("echo 0", {"CUDA_VISIBLE_DEVICES": "-1"}, "cpu", False),
    ("echo 0", {"NVIDIA_VISIBLE_DEVICES": "void"}, "cpu", False),
    ("echo 0", {"IRONMULE_INSTALL_BACKEND": "cpu"}, "cpu", False),
    ("exit 1", {"IRONMULE_INSTALL_BACKEND": "cuda"}, "cuda", False),
    ("echo 0", {"IRONMULE_INSTALL_BACKEND": "other"}, None, False),
])
def test_linux_installer_needs_a_visible_board_or_an_explicit_backend(tmp_path, probe, extra, expected, query):
    def script(name, body):
        file = tmp_path / name
        file.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        file.chmod(0o700)

    script("uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac')
    script("nvidia-smi", 'echo queried > query\n' + probe)
    script("timeout", 'test "$1 $2 $3" = "-k 2 5" && shift 3 && exec "$@"')
    script("uv", 'printf "%s\\n" "$@" > request\nexit 42')
    result = subprocess.run(["/bin/sh", str(Path(__file__).resolve().parents[2] / "install.sh")],
                            cwd=tmp_path, env={"PATH": str(tmp_path), "HOME": str(tmp_path), **extra},
                            capture_output=True, text=True, timeout=5)
    assert (tmp_path / "query").exists() is query
    if expected is None:
        assert result.returncode != 0 and "IRONMULE_INSTALL_BACKEND" in result.stderr
        assert not (tmp_path / "request").exists()
    else:
        assert result.returncode == 42
        assert (tmp_path / "request").read_text().splitlines()[-1].startswith(f"ironmule[{expected}] @ ")


def test_benchmark_reports_an_uncached_model_without_a_traceback(tmp_path):
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "nothing-here"),
        "HF_HUB_CACHE": str(tmp_path / "nothing-here" / "hub"),
    }
    done = subprocess.run(
        [sys.executable, "-m", "ironmule_cli", "benchmark",
         "--model", "mlx-community/gemma-3-4b-it-4bit"],
        cwd=Path(__file__).resolve().parents[2],
        env=env, capture_output=True, text=True,
    )
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "hf download mlx-community/gemma-3-4b-it-4bit" in done.stderr


def test_models_reports_a_broken_runtime_install_without_a_traceback(tmp_path):
    """`models` reads the cache through `ironmule`, so a broken MLX must not traceback."""
    script = (
        "import sys\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "import ironmule_cli\n"
        "sys.exit(ironmule_cli.main(['models']))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True,
    )
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "ironmule doctor" in done.stderr


def _cache(*revisions, repo_id="org/model"):
    from types import SimpleNamespace as NS

    revs = [NS(commit_hash=r, snapshot_path=f"/cache/{r}") for r in revisions]
    return NS(repos=[NS(repo_id=repo_id, repo_type="model", revisions=revs)], warnings=())


def test_nothing_cached_says_so_and_repeats_the_revision():
    """Without the revision the user fetches `main`, which still will not resolve."""
    from types import SimpleNamespace as NS

    from ironmule.model_identity import ModelIdentityError, select_cached_snapshot

    empty = NS(repos=(), warnings=())
    with pytest.raises(ModelIdentityError) as caught:
        select_cached_snapshot(empty, "org/model", revision="abc123")
    message = str(caught.value)
    assert "model is not cached" in message
    assert "hf download org/model --revision abc123" in message


def test_wrong_revision_does_not_claim_the_model_is_missing():
    """It is cached, just not at that pin. Saying otherwise blames the wrong thing."""
    from ironmule.model_identity import ModelIdentityError, select_cached_snapshot

    with pytest.raises(ModelIdentityError) as caught:
        select_cached_snapshot(_cache("aaa111"), "org/model", revision="bbb222")
    message = str(caught.value)
    assert "model is not cached" not in message
    assert "is cached, but not at revision 'bbb222'" in message
    assert "ironmule models --model org/model" in message


def test_ambiguous_revision_does_not_advise_a_flag_the_cli_lacks():
    """`ironmule_cli` has no --revision; pinning is a Python API argument."""
    from ironmule.model_identity import ModelIdentityError, select_cached_snapshot

    with pytest.raises(ModelIdentityError) as caught:
        select_cached_snapshot(_cache("aaa111", "bbb222"), "org/model")
    message = str(caught.value)
    assert "Runtime.load" in message
    assert "--revision" not in message.split("Runtime.load")[0]


def test_terminal_gets_colour_and_pipes_keep_plain_text(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_doctor_checks", lambda: [
        ("MLX", True, "0.32.0"), ("MLX Metal device", False, "no GPU")])
    assert cli.main(["doctor"]) == 1
    plain = capsys.readouterr().out
    assert "[OK] MLX: 0.32.0" in plain and "[FAIL] MLX Metal device" in plain
    assert "\033[" not in plain
    monkeypatch.setattr(cli, "fancy", lambda stream=None: True)
    assert cli.main(["doctor"]) == 1
    card = capsys.readouterr().out
    assert "\033[" in card and "✓" in card and "✗" in card and "Not ready" in card
    assert cli.main(["--help"]) == 0
    welcome = capsys.readouterr().out
    assert "IronMule" in welcome and "Measure and tune" in welcome and "╭" in welcome


def test_colour_needs_a_utf8_terminal_and_respects_no_color(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert cli.fancy(SimpleNamespace(isatty=lambda: True, encoding="utf-8"))
    assert not cli.fancy(SimpleNamespace(isatty=lambda: False, encoding="utf-8"))
    assert not cli.fancy(SimpleNamespace(isatty=lambda: True, encoding="ascii"))
    monkeypatch.setenv("NO_COLOR", "1")
    assert not cli.fancy(SimpleNamespace(isatty=lambda: True, encoding="utf-8"))
