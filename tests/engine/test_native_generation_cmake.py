"""Use actual CMake/Ninja metadata across a native compile and warm relink. No GPU."""
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import generation_build as images


@pytest.mark.skipif(not all(shutil.which(x) for x in ("cmake", "ninja", "cc")), reason="needs CMake, Ninja and cc")
def test_seal_real_cmake_after_cold_build_and_relink_then_refuse_new_cpu(tmp_path):
    args = SimpleNamespace(bindings=tmp_path / "source", build=tmp_path / "cache")
    tree = args.bindings / "vendor/llama.cpp"
    tree.mkdir(parents=True)
    (tree / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(example C)\nadd_executable(native main.c)\n")
    root = tmp_path / "history"
    memory = Memory(root)
    memory.verify()
    base = {"hardware": {"cpu": "fixture 1"},
            "runtime": {"build_cache": images.CACHE_VERSION, "bindings_sha256": "a"*64}}
    for n in (0, 1):
        (tree / "main.c").write_text(f"int main(void) {{ return {n}; }}\n")
        with images.native_cache(args, Memory(root), base) as seal:
            if not n:
                subprocess.run(["cmake", "-S", tree, "-B", args.build, "-G", "Ninja"], check=True, timeout=30)
            subprocess.run(["cmake", "--build", args.build], check=True, timeout=30)
            seal()
        assert subprocess.run([args.build / "native"], check=False, timeout=5).returncode == n
    base["hardware"]["cpu"] = "fixture 2"
    with pytest.raises(ValueError, match="native cache"), images.native_cache(args, Memory(root), base):
        pytest.fail("new CPU reused stale configuration")
