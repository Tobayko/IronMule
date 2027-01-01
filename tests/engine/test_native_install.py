"""Supply-chain and fallback checks. These fixtures never load synthetic binaries."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

import pytest

from ironmule import dream
import ironmule_cli
import ironmule_controller
from ironmule_product import live_learning
from ironmule_product import native_install as native
from ironmule_product.errors import InvalidRequest, NativeInstallError


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux native builder")
LOOKUPS = {"experiment_planner": dream.library_path, "online_controller": ironmule_controller.default_library_path,
           "serving_learner": live_learning.default_library_path}


@pytest.fixture()
def built(tmp_path, monkeypatch):
    directory = tmp_path / "chosen build"
    bundle = directory / "runtime"
    directory.mkdir(mode=0o700)
    bundle.mkdir(mode=0o700)
    for name in native.LIBS.values():
        (bundle / name).write_bytes(name.encode())
    (bundle / native.RECEIPT).write_text(json.dumps(native._receipt(bundle, native._inputs()), sort_keys=True))
    monkeypatch.setenv(native.ENV, str(directory))
    return directory


def test_doctor_reports_both_failures_and_suppresses_private_paths(built, tmp_path, monkeypatch, capsys):
    """A missing backend must not hide a second fault in the learning libraries."""
    calls = []
    monkeypatch.setattr(native, "_probe", lambda directory: calls.append(directory))
    monkeypatch.setattr(ironmule_cli, "_doctor_checks", lambda: pytest.fail("unselected MLX"))
    cmd = ["doctor", "--json", "--native-dir", str(built)]
    assert ironmule_cli.main(cmd) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ready"] and len(data["checks"]) == 1 and data["checks"][0]["ok"]
    monkeypatch.setenv(native.ENV, str(tmp_path / "irrelevant default"))
    (built / "runtime" / native.LIBS["serving_learner"]).write_bytes(b"wrong")
    assert ironmule_cli.main([*cmd, "--ggml-dir", str(tmp_path / "missing")]) == 1
    raw = capsys.readouterr().out
    data = json.loads(raw)
    assert str(tmp_path) not in raw and not data["ready"]
    assert [row["ok"] for row in data["checks"]] == [False, False]
    assert calls == [built]


def test_only_explicitly_selected_libraries_supersede_the_checkout(built, monkeypatch):
    for name, lookup in LOOKUPS.items():
        assert lookup() == built / "runtime" / native.LIBS[name]
    monkeypatch.delenv(native.ENV)
    for name, lookup in LOOKUPS.items():
        assert lookup() == native.ROOT / "native" / name / "target/release" / native.LIBS[name]


def test_doctor_refuses_a_timed_out_native_probe_after_a_valid_receipt(built, monkeypatch, capsys):
    """A file match alone is insufficient and the command line can contain private paths."""
    def timeout(directory):
        raise native.subprocess.TimeoutExpired(["check", str(directory)], 60)

    monkeypatch.setattr(native, "_probe", timeout)
    assert ironmule_cli.main(["doctor", "--json", "--native-dir", str(built)]) == 1
    raw = capsys.readouterr().out
    assert str(built) not in raw
    data = json.loads(raw)
    assert not data["ready"] and "ironmule native check" in data["checks"][0]["detail"]


@pytest.mark.parametrize("damage", ["truncated", "extra", "receipt", "shared", "modified", "old_version", "machine"])
def test_damage_refuses_every_component_and_preserves_reference(built, damage, monkeypatch, tmp_path):
    bundle = built / "runtime"
    if damage == "truncated":
        (bundle / native.LIBS["online_controller"]).write_bytes(b"")
    elif damage == "extra":
        (bundle / "unexpected.so").touch()
    elif damage == "receipt":
        (bundle / native.RECEIPT).write_text("{")
    elif damage == "shared":
        bundle.chmod(0o750)
    elif damage == "modified":
        (bundle / native.LIBS["serving_learner"]).write_bytes(b"x" * len(native.LIBS["serving_learner"]))
    elif damage == "old_version":
        monkeypatch.setattr(native, "_inputs", lambda: "0" * 64)
    elif damage == "machine":
        monkeypatch.setattr(native.platform, "machine", lambda: "other")
    for lookup in LOOKUPS.values():
        with pytest.raises(NativeInstallError, match=native.ENV):
            lookup()
    monkeypatch.setattr(native, "_probe", lambda *a: pytest.fail("ran an invalid binary"))
    monkeypatch.setattr(live_learning, "_load", lambda *a: pytest.fail("loaded an invalid binary"))
    assert ironmule_cli.main(["native", "check"]) == 1
    state = tmp_path / "untouched"
    learner = live_learning.LiveLearning(state, {"worker_sources_sha256": "a" * 64}, capacity=4,
                                         reference_width=4, reference_gather_ms=0, join=False,
                                         max_pending=4, request_timeout_s=30)
    assert not learner.eligible and native.ENV in learner.reason
    assert learner.status()["strategy"]["active"] == "reference" and not state.exists()


def test_source_and_packaged_inputs_are_identical_and_exclude_targets(tmp_path, monkeypatch):
    packaged = tmp_path / "ironmule_native"
    expected = native._inputs(packaged)
    for name in ("ironmule/_version.py", "ironmule_controller.py", "ironmule/dream.py",
                 "ironmule_product/live_learning.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(native.ROOT / name, tmp_path / name)
    monkeypatch.setattr(native, "ROOT", tmp_path)
    assert native._inputs() == expected
    assert not list(packaged.rglob("target")) and not list(packaged.rglob("*.so"))
    source = packaged / "optimizer/src/lib.rs"
    source.write_bytes(source.read_bytes() + b"\n")
    assert native._inputs() != expected
    (packaged / "serving_learner/Cargo.lock").unlink()
    with pytest.raises(FileNotFoundError):
        native._inputs()


def test_native_toolchain_is_offline_and_cannot_reuse_a_partial_set(tmp_path, monkeypatch):
    output = tmp_path / "build"
    monkeypatch.setattr(native.shutil, "which", lambda _: "cargo")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "old"))
    calls = []

    def build_step(command, work, env):
        assert {"--lib", "--release", "--locked", "--offline"} <= set(command)
        assert env["CARGO_NET_OFFLINE"] == "true" and Path(env["CARGO_HOME"]).parent == work
        assert env["RUSTUP_AUTO_INSTALL"] == "0"
        target = Path(command[command.index("--target-dir") + 1])
        assert target.parent == work and str(target) != os.environ["CARGO_TARGET_DIR"]
        manifest = Path(command[command.index("--manifest-path") + 1])
        assert manifest.is_relative_to(work) and manifest.is_file()
        name = manifest.parent.name
        calls.append(name)
        (target / "release").mkdir(parents=True, exist_ok=True)
        (target / "release" / native.LIBS[name]).write_bytes(b"fixture")

    def fail_probe(work):
        assert not (output / "runtime").exists()
        native.verify(work)
        raise InvalidRequest("stop before publish")

    monkeypatch.setattr(native, "run_tool", build_step)
    monkeypatch.setattr(native, "_probe", fail_probe)
    assert ironmule_cli.main(["native", "build", "--output", str(output)]) == 1
    assert tuple(calls) == native.CRATES and not output.exists()


def test_probe_has_empty_private_state_and_no_account_environment(built, monkeypatch):
    monkeypatch.setenv("IRONMULE_HOME", "sensitive")
    monkeypatch.setenv("IRONMULE_API_KEY", "sensitive")
    monkeypatch.setenv("CARGO_HOME", "sensitive")
    folders = []

    def run(command, *, cwd, env, stdin, stdout, timeout):
        assert stdout == native.subprocess.DEVNULL
        assert command[1:3] == ["-I", "-B"] and 0 < timeout <= 60
        assert env["HOME"] == cwd == env["TMPDIR"] and env[native.ENV] == str(built)
        assert "sensitive" not in env.values() and stdin == native.subprocess.DEVNULL
        assert Path(cwd).stat().st_mode & 0o077 == 0
        folders.append(Path(cwd))
        return native.subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(native.subprocess, "run", run)
    assert native.main(["check", str(built)]) == 1
    assert len(folders) == 1 and not folders[0].exists()
