"""Install contracts with a tiny synthetic source and no network or native code."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

import pytest

import ironmule_cli
from ironmule_product import cli, ggml_install as install
from ironmule_product.errors import InvalidRequest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux GGML builder")


@pytest.fixture()
def archive(tmp_path, monkeypatch):
    path = tmp_path / "local.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name in ("llama_cpp/__init__.py", "llama_cpp/llama_cpp.py", "LICENSE.md",
                     "vendor/llama.cpp/LICENSE"):
            member = tarfile.TarInfo(f"{install.SOURCE}/{name}")
            member.size = 5
            tar.addfile(member, io.BytesIO(b"local"))
    monkeypatch.setattr(install, "SIZE", path.stat().st_size)
    monkeypatch.setattr(install, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(install.shutil, "which", lambda _: "cmake")
    monkeypatch.setattr(install.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    return path


def _fake_build(source, build, jobs, cuda):
    assert (source / "llama_cpp/__init__.py").read_bytes() == b"local"
    lib = build / "bin"
    lib.mkdir(parents=True)
    for name in ("libllama.so", "libggml.so", "libggml-cpu.so"):
        (lib / (name + ".1")).write_bytes(b"fixture")
        (lib / name).symlink_to(name + ".1")


@pytest.fixture()
def directory(archive, monkeypatch, tmp_path):
    output = tmp_path / "my test"
    monkeypatch.setattr(install, "_compile", _fake_build)

    def verify_stage(bundle, cuda):
        assert not (output / "runtime").exists() and cuda is None
        assert (bundle / "lib/libllama.so").read_bytes() == b"fixture"

    monkeypatch.setattr(install, "_probe", verify_stage)
    assert ironmule_cli.main(["ggml", "build", "--output", str(output), "--archive", str(archive)]) == 0
    return output


@pytest.mark.parametrize("cuda", [None, "86"])
def test_doctor_checks_the_selected_build_and_refuses_a_provider_mismatch(directory, monkeypatch, capsys, cuda):
    """Do not send users of the new builder to an unrelated system installation."""
    bundle = directory / "runtime"
    if cuda:
        (bundle / "lib/libggml-cuda.so").write_bytes(b"fixture")
        (bundle / install.RECEIPT).write_text(json.dumps(install._receipt(bundle, cuda), sort_keys=True))
    calls = []
    monkeypatch.setattr(install, "_probe", lambda path, arch: calls.append((path, arch)))
    monkeypatch.setattr(ironmule_cli, "_doctor_checks", lambda: pytest.fail("unselected MLX"))
    monkeypatch.setattr(ironmule_cli, "_ggml_check", lambda *_: pytest.fail("unselected system library"))
    capsys.readouterr()
    cmd = ["doctor", "--json", "--ggml-dir", str(directory)]
    assert ironmule_cli.main(cmd) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ready"] and data["performance_claim"] is False
    assert len(data["checks"]) == 1 and data["checks"][0]["ok"]
    assert ("cuda" if cuda else "cpu") in data["checks"][0]["name"].lower()
    assert "F32" in data["checks"][0]["detail"]
    assert ironmule_cli.main([*cmd, "--ggml", "cpu" if cuda else "cuda"]) == 1
    assert not json.loads(capsys.readouterr().out)["ready"]
    (bundle / "lib/libllama.so.1").write_bytes(b"changed")
    assert ironmule_cli.main(cmd) == 1
    assert not json.loads(capsys.readouterr().out)["ready"]
    assert calls == [(bundle.resolve(), cuda)]


@pytest.mark.parametrize("damage", ["short", "long", "same_size", "symlink"])
def test_no_extraction_or_build_on_wrong_archive(archive, tmp_path, monkeypatch, damage):
    output = tmp_path / "output"
    data = archive.read_bytes()
    if damage == "symlink":
        archive.rename(tmp_path / "copy")
        archive.symlink_to(tmp_path / "copy")
    else:
        archive.write_bytes({"short": data[:-1], "long": data + b"x",
                             "same_size": data[:-1] + bytes([data[-1] ^ 1])}[damage])
    monkeypatch.setattr(install.tarfile, "open", lambda *a, **k: pytest.fail("read unverified input"))
    monkeypatch.setattr(install, "_compile", lambda *a: pytest.fail("started compiler"))
    assert install.main(["build", "--output", str(output), "--archive", str(archive)]) == 1
    assert not output.exists()


def test_explicit_download_uses_only_the_pinned_release(archive, monkeypatch, tmp_path):
    calls = []

    def download(url, timeout):
        calls.append(url)
        assert 0 < timeout <= 60
        return io.BytesIO(archive.read_bytes())

    monkeypatch.setattr(install.urllib.request, "urlopen", download)
    assert (install._source(tmp_path, None) / "LICENSE.md").is_file()
    assert calls == [install.URL]
    assert install.URL.startswith("https://files.pythonhosted.org/") and install.URL.endswith(install.SOURCE + ".tar.gz")


@pytest.mark.parametrize("flags", [[], ["--d"], ["--download", "--archive", "also-local"],
                                    ["--download", "--cuda", "86;89"], ["--download", "--jobs", "0"]])
def test_invalid_build_never_fetches_or_writes(tmp_path, monkeypatch, flags):
    output = tmp_path / "output"
    monkeypatch.setattr(install, "_source", lambda *a: pytest.fail("unexpected download"))
    with pytest.raises(SystemExit) as exc:
        install.main(["build", "--output", str(output), *flags])
    assert exc.value.code == 2 and not output.exists()


def test_explicit_cuda_cannot_be_substituted_by_a_cpu_only_build(archive, tmp_path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setattr(install, "_compile", _fake_build)
    monkeypatch.setattr(install, "_probe", lambda *a: pytest.fail("wrong device reached the probe"))
    assert install.main(["build", "--output", str(output), "--archive", str(archive), "--cuda", "86"]) == 1
    assert not output.exists()


def test_isolated_worker_import_never_modifies_the_checked_backend(directory):
    """-I ignores PYTHONDONTWRITEBYTECODE. A normal worker must still leave the receipt valid."""
    from pathlib import Path

    bindings = directory / "runtime/python"
    package = bindings / "llama_cpp"
    (package / "__init__.py").write_text("from .llama_cpp import value\n")
    (package / "llama_cpp.py").write_text("value = 42\n")
    receipt = directory / "runtime" / install.RECEIPT
    receipt.write_text(json.dumps(install._receipt(directory / "runtime", None), sort_keys=True))
    expected = install.verify(directory)
    script = """
import sys
assert sys.flags.isolated and not sys.dont_write_bytecode
sys.path.insert(0,sys.argv[1])
from ironmule_devices import bindings
assert bindings().value == 42 and not sys.dont_write_bytecode
"""
    proc = subprocess.run([sys.executable, "-I", "-u", "-c", script, str(Path(__file__).resolve().parents[2])],
                          cwd=directory, env={**os.environ, "IRONMULE_GGML_BINDINGS": str(bindings),
                                              "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert not list(package.rglob("*.pyc"))
    assert install.verify(directory) == expected


def test_device_failure_never_commits_or_replaces_a_runtime(archive, tmp_path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setattr(install, "_compile", _fake_build)

    def reject(*args):
        raise subprocess.TimeoutExpired("probe", 60)

    monkeypatch.setattr(install, "_probe", reject)
    flags = ["build", "--output", str(output), "--archive", str(archive)]
    assert install.main(flags) == 1
    assert not output.exists()
    output.mkdir()
    original = output / "original"
    original.write_bytes(b"keep")
    monkeypatch.setattr(install, "_source", lambda *a: pytest.fail("attempted overwrite"))
    assert install.main(flags) == 1
    assert original.read_bytes() == b"keep"


@pytest.mark.parametrize("damage", ["library", "python", "added", "link", "receipt", "mode", "provider", "hardlink"])
def test_check_and_launch_reject_damaged_install_before_native_code(directory, tmp_path, monkeypatch, damage):
    bundle = directory / "runtime"
    library = bundle / "lib/libggml.so"
    receipt = bundle / install.RECEIPT
    if damage == "library":
        library.write_bytes(b"changed")
    elif damage == "python":
        (bundle / "python/llama_cpp/__init__.py").unlink()
    elif damage == "added":
        (bundle / "python/another.py").write_text("raise RuntimeError")
    elif damage == "link":
        copy = tmp_path / "external"
        copy.write_bytes(library.read_bytes())
        library.unlink()
        library.symlink_to(copy)
    elif damage == "receipt":
        receipt.write_bytes(b"{")
    elif damage == "mode":
        directory.chmod(0o755)
    elif damage == "provider":
        receipt.write_text(json.dumps({**json.loads(receipt.read_bytes()), "cuda": "86"}))
    else:
        os.link(library.resolve(), tmp_path / "copy")
    monkeypatch.setattr(install, "_probe", lambda *a: pytest.fail("started native code"))
    assert install.main(["check", str(directory)]) == 1
    monkeypatch.setattr(cli, "_serve", lambda *a, **k: pytest.fail("started a worker"))
    assert cli.dispatch("serve", ["--gguf", "model.gguf", "--ggml-dir", str(directory)]) == 1


@pytest.mark.parametrize("cuda,layers,cpu", [(None, None, True), ("86", None, False), ("86", "0", True)])
def test_gguf_chat_defaults_follow_the_selected_bundle_not_an_unrelated_mlx_device(
        directory, tmp_path, monkeypatch, cuda, layers, cpu):
    from ironmule_product.state import ProductStore

    if cuda:
        bundle = directory / "runtime"
        (bundle / "lib/libggml-cuda.so").write_bytes(b"fixture")
        (bundle / install.RECEIPT).write_text(json.dumps(install._receipt(bundle, cuda), sort_keys=True))
    if layers is None:
        monkeypatch.delenv("IRONMULE_GGML_GPU_LAYERS", raising=False)
    else:
        monkeypatch.setenv("IRONMULE_GGML_GPU_LAYERS", layers)
    monkeypatch.setattr(cli, "_cpu_only", lambda: not cpu)
    store = ProductStore(tmp_path / "state")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    command = []
    monkeypatch.setattr(cli, "serve", lambda argv, **_: command.extend(argv) or 0)
    assert cli.start(["--state-dir", str(store.root), "--gguf", str(model), "--ggml-dir", str(directory)]) == 0
    assert ("--no-thinking" in command) is cpu
    assert store.settings()["request_timeout_s"] == (cli.CPU_REQUEST_TIMEOUT_S if cpu else 120)


def test_relocated_runtime_is_local_to_this_launch_even_after_failure(directory, tmp_path, monkeypatch):
    target = directory.rename(tmp_path / "new location")
    assert install.verify(target)["sha256"] == install.SHA256
    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    monkeypatch.setenv("IRONMULE_GGML_BINDINGS", "previous")
    monkeypatch.delenv("LLAMA_CPP_LIB_PATH", raising=False)
    options = dict(os.environ)
    previous = sys.dont_write_bytecode
    path = list(sys.path)
    model = tmp_path / "local.gguf"
    model.touch()
    seen = []

    def serve(args, **kwargs):
        assert args.gguf == str(model)
        assert os.environ["IRONMULE_GGML_BINDINGS"] == str(target / "runtime/python")
        assert os.environ["LLAMA_CPP_LIB_PATH"] == str(target / "runtime/lib")
        assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
        sys.path.insert(0, os.environ["IRONMULE_GGML_BINDINGS"])
        seen.append(args.agent)
        raise InvalidRequest("gate failed")

    monkeypatch.setattr(cli, "_serve", serve)
    assert cli.dispatch("start", ["--gguf", str(model), "--ggml-dir", str(target), "--agent", "on",
                                  "--state-dir", str(tmp_path / "state")]) == 1
    assert seen == ["on"]
    assert options == dict(os.environ) and previous == sys.dont_write_bytecode and sys.path == path


@pytest.mark.parametrize("command", ["start", "serve"])
def test_never_select_a_managed_backend_for_an_mlx_model(command, tmp_path):
    root = tmp_path / "state"
    with pytest.raises(SystemExit) as exc:
        cli.dispatch(command, ["--model", "registered", "--ggml-dir", "ggml", "--state-dir", str(root)])
    assert exc.value.code == 2 and not root.exists()
