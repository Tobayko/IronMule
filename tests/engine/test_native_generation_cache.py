"""Private CMake cache binding and controller preflight. No CUDA or model load."""
from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import generation_build as images
from lab.portable_gpu import generation_recovery, generations, reduction_build


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    args = SimpleNamespace(action="learn", evolve=None, rounds=1, continuous=False, state=tmp_path / "study",
                           bindings=tmp_path / "bindings", build=tmp_path / "native", jobs=1)
    args.state.mkdir(mode=0o700)
    tree = args.bindings / "vendor/llama.cpp"
    tree.mkdir(parents=True)
    (tree / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n")
    memory = Memory(args.state / "experience")
    memory.verify()
    base = {"hardware": {"gpu": "fixture", "cc": "8.9", "device_sha256": "a"*64, "cpu": "first",
                         "driver": "fixture", "arch": "x86_64", "vram_mib": 46000},
            "runtime": {"build_cache": images.CACHE_VERSION, "bindings_sha256": "b"*64,
                        "trial_proof": generation_recovery.VERSION}}
    monkeypatch.setattr(generations, "binding", lambda _: base)
    return args, memory, base


def _configure(args):
    # Synthetic CMake/Ninja metadata. Use the actual pinned generator keys.
    build = args.build
    (build / "CMakeFiles").mkdir()
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={args.bindings}/vendor/llama.cpp\n"
        f"CMAKE_CACHEFILE_DIR:INTERNAL={build}\nCMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=native\n")
    (build / "build.ninja").write_text("include CMakeFiles/rules.ninja\n")
    (build / "CMakeFiles/rules.ninja").write_text("# test only\n")


def _warm(study):
    args, memory, base = study
    with images.native_cache(args, memory, base) as seal:
        _configure(args)
        seal()
    return args.build / images._CACHE_TAG


def test_new_controller_build_seals_once_before_probe_and_reuses_warm_cache(study, monkeypatch):
    args, memory, _ = study
    calls = []

    def builder(tree, build, shape, jobs, log):
        assert tree == args.bindings / "vendor/llama.cpp" and build == args.build and shape is None
        if not calls:
            _configure(args)
        calls.append("build")

    def probe(library):
        assert library == args.build / "bin/libggml-cuda.so"
        assert (args.build / images._CACHE_TAG).stat().st_size == 32
        calls.append("probe")
        raise RuntimeError("controlled stop before loading CUDA")

    monkeypatch.setattr(reduction_build, "build", builder)
    monkeypatch.setattr(reduction_build, "probe", probe)
    with pytest.raises(RuntimeError, match="controlled stop"):
        generations.run(args)
    receipt = args.build / images._CACHE_TAG
    stamp = receipt.stat()
    assert generations.run(args) == 0  # interrupted folder recovered without a second compilation
    assert calls == ["build", "probe"]
    with pytest.raises(RuntimeError, match="controlled stop"):
        generations.run(args)
    assert calls == ["build", "probe"] * 2
    assert os.path.samestat(receipt.stat(), stamp) and receipt.stat().st_mtime_ns == stamp.st_mtime_ns
    assert memory.verify()["entries"] == 0


@pytest.mark.parametrize("field,value", [("cpu", "other"), ("arch", "other"), ("device_sha256", "d" * 64),
                                          ("cc", "8.6"), ("driver", "other")])
def test_machine_switch_cannot_reuse_previous_native_code_or_start_a_trial(study, monkeypatch, field, value):
    args, memory, base = study
    receipt = _warm(study)
    original = copy.deepcopy(base)
    before = receipt.read_bytes()
    base["hardware"][field] = value
    monkeypatch.setattr(generation_recovery, "begin", lambda *_: pytest.fail("unnecessary trial"))
    with pytest.raises(ValueError, match="native cache"):
        generations.run(args)
    assert not list(args.state.glob("pending-*"))
    assert receipt.read_bytes() == before
    with images.native_cache(args, memory, original) as check:
        check()
    new = SimpleNamespace(**{**vars(args), "build": args.build.with_name("second")})
    _warm((new, memory, base))
    with pytest.raises(ValueError, match="native cache"), images.native_cache(new, memory, original):
        pytest.fail("different device reused the second build")


def test_no_adoption_of_unbound_warm_directory_or_competing_writer(study):
    args, memory, base = study
    args.build.mkdir(mode=0o700)
    _configure(args)
    before = {p: p.read_bytes() for p in args.build.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="unbound"):
        generations.run(args)
    assert {p: p.read_bytes() for p in args.build.rglob("*") if p.is_file()} == before
    assert not list(args.state.glob("pending-*"))
    args.build = args.build.with_name("private")
    with (images.native_cache(args, memory, base), pytest.raises(BlockingIOError),
          images.native_cache(args, memory, base)):
        pytest.fail("concurrent build")


def test_private_cache_is_bound_to_source_and_journal(study, tmp_path):
    args, _, base = study
    receipt = _warm(study)
    first = receipt.read_bytes()
    other = Memory(tmp_path / "other")
    other.verify()
    with pytest.raises(ValueError, match="native cache"), images.native_cache(args, other, base):
        pytest.fail("unrelated journal reused the cache")
    base["runtime"]["bindings_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="native cache"):
        generations.run(args)
    base["runtime"]["bindings_sha256"] = "b" * 64
    (args.bindings / "vendor/llama.cpp/CMakeLists.txt").write_text("changed source")
    with pytest.raises(ValueError, match="native cache"):
        generations.run(args)
    args.bindings = tmp_path / "other-source"
    tree = args.bindings / "vendor/llama.cpp"
    tree.mkdir(parents=True)
    (tree / "CMakeLists.txt").write_text("different")
    with pytest.raises(ValueError, match="another source"):
        generations.run(args)
    assert receipt.read_bytes() == first and not list(args.state.glob("pending-*"))


@pytest.mark.parametrize("file", ["build.ninja", "CMakeFiles/rules.ninja", "CMakeCache.txt", images._CACHE_TAG])
def test_mutated_or_redirected_build_metadata_never_reaches_compiler(study, file):
    args, _, _ = study
    _warm(study)
    target = args.build / file
    raw = target.read_bytes()
    target.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="native cache"):
        generations.run(args)
    target.write_bytes(raw)
    moved = target.with_name("foreign")
    target.rename(moved)
    target.symlink_to(moved)
    with pytest.raises(ValueError, match="unsafe native"):
        generations.run(args)
    assert moved.read_bytes() == raw and not list(args.state.glob("pending-*"))


def test_mismatched_cmake_source_cannot_receive_a_new_receipt(study):
    args, memory, base = study
    with images.native_cache(args, memory, base) as seal:
        _configure(args)
        with (args.build / "CMakeCache.txt").open("a") as out:
            out.write("CMAKE_HOME_DIRECTORY:INTERNAL=/elsewhere\n")
        with pytest.raises(ValueError, match="another source"):
            seal()
    assert not (args.build / images._CACHE_TAG).exists()


def test_explicit_sm86_mode_is_rejected_before_pending_or_build(study, monkeypatch):
    args, memory, base = study
    args.ttft = args.evolve = True
    monkeypatch.setattr(generation_recovery, "begin", lambda *_: pytest.fail("unsupported trial"))
    with pytest.raises(ValueError, match="SM86"):
        generations.run(args)
    assert not list(args.state.glob("pending-*")) and not args.build.exists()
    assert memory.verify()["entries"] == 0
    args.evolve = None
    assert not generations._evolving(args, base)


def test_cpu_feature_mask_and_redirected_library_output_block_reuse(study, tmp_path, monkeypatch):
    from pathlib import Path

    args, _, _ = study
    _warm(study)
    read = Path.read_text
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda path, *a, **k: (
            "flags : changed" if path == Path("/proc/cpuinfo") else read(path, *a, **k)))
        with pytest.raises(ValueError, match="native cache"):
            generations.run(args)
    external = tmp_path / "outside"
    external.mkdir()
    (args.build / "bin").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="native build directory"):
        generations.run(args)
    assert not list(external.iterdir()) and not list(args.state.glob("pending-*"))
