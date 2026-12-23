"""Private payload boundary tests. Never call setup, a service, or a provider."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from lab.portable_gpu import profile_worker as worker
from lab.portable_gpu import profile_worker_probe as probe


@pytest.fixture(scope="module")
def bundle():
    base = os.environ.get("IRONMULE_TEST_PRIVATE_WORKER")
    if not base:
        pytest.skip(
            "set IRONMULE_TEST_PRIVATE_WORKER to the pinned V42 private archive"
        )
    files = worker.assemble(Path(base))
    return files, worker._pack(files)


def test_controlled_reader_rejects_foreign_files_and_blocking_inputs(tmp_path):
    original = tmp_path / "host"
    original.write_bytes(b"abc")
    with pytest.raises(ValueError):
        worker._read(original, 2)
    for name in ("symlink", "hardlink", "fifo", "directory"):
        path = tmp_path / name
        if name == "symlink":
            path.symlink_to(original)
        elif name == "hardlink":
            path.hardlink_to(original)
        elif name == "fifo":
            os.mkfifo(path)
        else:
            path.mkdir()
        with pytest.raises(ValueError):
            worker._read(path)
    with pytest.raises(ValueError):
        worker._read(original)


def test_pinned_input_required_before_archive_decoding(monkeypatch, tmp_path):
    path = tmp_path / "payload.tgz"
    path.write_bytes(b"not an archive")
    monkeypatch.setattr(
        worker.tarfile,
        "open",
        lambda *a, **kw: pytest.fail("decoded an untrusted file"),
    )
    with pytest.raises(ValueError, match="base digest"):
        worker._previous(path)


def test_missing_stage_module_cannot_fall_back_to_the_real_checkout(tmp_path):
    package = tmp_path / "im"
    package.mkdir()
    guard = probe._Local(package)
    with pytest.raises(ValueError, match="foreign module"):
        guard.find_spec("ironmule", [str(worker.ROOT)])
    with pytest.raises(ModuleNotFoundError):
        guard.find_spec("ironmule", [str(package)])
    (package / "lab").mkdir()
    with pytest.raises(ValueError, match="foreign module"):
        guard.find_spec("lab", [str(package), str(worker.ROOT)])
    assert guard.find_spec("lab", [str(package)]) is not None


def test_preflight_has_no_inherited_environment_or_implicit_stage():
    prefix = b"export IRONMULE_PROFILE_PREFIX=paired-prefix-v1\n"
    active = b"export IRONMULE_PROFILE_FRONT=mixed-rows-v1\n"
    for script in (b"", prefix * 2, prefix + active):
        with pytest.raises(ValueError):
            worker._script(b"cd /work/im\n" + script, setup=False)
    for setup in (True, False):
        with pytest.raises(ValueError):
            worker._script(prefix, setup=setup)


def test_full_build_is_reproducible_in_an_isolated_process(
    bundle, monkeypatch, tmp_path
):
    files, raw = bundle
    assert len(files) == 301 and len(raw) < worker.LIMIT
    assert worker._sha(files["inventory.txt"]) == worker.INVENTORY
    assert {k for k in files if worker._mode(k) == 0o700} == worker.EXECUTABLE
    for name in ("setup.sh", "stage.sh"):
        script = files[name]
        assert script.count(b"export IRONMULE_PROFILE_FRONT=mixed-rows-v1\n") == 1
        assert script.index(b"IRONMULE_PROFILE_FRONT=") < script.index(b"python - ")
        assert b"sha256sum" in script
    assert (
        worker._pack(worker.assemble(os.environ["IRONMULE_TEST_PRIVATE_WORKER"])) == raw
    )
    trap = tmp_path / "sitecustomize.py"
    trap.write_text(
        'from pathlib import Path\nPath(__file__).with_suffix(".used").touch()'
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + str(worker.ROOT))
    monkeypatch.setenv("IRONMULE_PROFILE_FRONT", "stale")
    report = worker.check(raw, files)
    assert not trap.with_suffix(".used").exists()
    assert report["archive_sha256"] == worker._sha(raw)
    assert report["planner_restart"] == "synthetic" and report["seed_shape"] == [
        256,
        64,
    ]
    assert report["advice"]["proposal"] == {"stripe": 8, "packed": 1, "rows": [1, 4]}
    assert (
        report["j8_cells"] == 198
        and report["j16_cells"] == 18
        and report["prefix_sources"] == 5
    )
    assert (
        report["launch_authorized"]
        is report["serving_authorized"]
        is report["g2"]
        is False
    )
    assert report["device_measurements"] == 0 and "replayed_j8" not in report


def test_resealed_script_or_foreign_executable_is_rejected_before_staging(
    bundle, tmp_path
):
    files, raw = bundle
    root = tmp_path / "unpacked"
    for key in (
        "stage.sh",
        "setup.sh",
        worker.PLANNER,
        "../escape",
        "im/extra.py",
        worker.LAB + "paired_watch.py",
        worker.LAB + "profile_panel.py",
    ):
        bad = {k: v for k, v in files.items() if k != "inventory.txt"}
        bad[key] = bad.get(key, b"") + b" "
        bad["inventory.txt"] = worker._manifest(bad)
        with pytest.raises(ValueError, match="release inventory"):
            worker._stage(raw, root, bad)
    assert not root.exists() and not (tmp_path / "escape").exists()
    with pytest.raises(ValueError, match="noncanonical"):
        worker._stage(raw + b"\0", root, files)
    assert not root.exists()


def test_runtime_sources_are_independently_bound_even_if_a_local_file_changes(
    bundle, monkeypatch
):
    base = os.environ["IRONMULE_TEST_PRIVATE_WORKER"]
    read = worker._read

    def changed(path, *args, **kwargs):
        raw = read(path, *args, **kwargs)
        return raw + b"\n" if Path(path).name == "profile_scalar.py" else raw

    monkeypatch.setattr(worker, "_read", changed)
    with pytest.raises(ValueError, match="runtime sources"):
        worker.assemble(base)


def test_each_missing_or_damaged_runtime_input_stops_before_execution(
    bundle, monkeypatch
):
    files, raw = bundle

    def reject(*a, **kw):
        pytest.fail("launched a corrupted worker")

    monkeypatch.setattr(subprocess, "run", reject)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "stage"
        worker._stage(raw, root, files)
        required = {
            worker.LAB + "profile_binding.py",
            worker.LAB + "profile_front.py",
            worker.LAB + "profile_scalar.py",
            worker.LAB + "mmvq_oracle.cu",
            worker.PLANNER,
            "seed.json",
            "screening/fixed-k",
            "pair/stock",
        }
        required.update(
            worker.LAB + f"results/rtx-a6000-{study}-{kind}-20261222.json"
            for study in ("short", "wake", "before")
            for kind in ("35b", "waves")
        )
        for key in sorted(required):
            original = root / key
            moved = Path(work) / "moved"
            original.rename(moved)
            with pytest.raises(ValueError, match="missing member"):
                worker._probe(root, files)
            moved.rename(original)
            original.write_bytes(files[key] + b" ")
            with pytest.raises(ValueError, match="installed member"):
                worker._probe(root, files)
            original.write_bytes(files[key])
        worker._verify_files(root, files)
        (root / "im/extra.py").write_text("")
        with pytest.raises(ValueError, match="installed member"):
            worker._probe(root, files)
