"""One private CPU process per experimental stage, no network adapter."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ironmule._experience_store import encode

from . import dream_native_adapt as adapt
from . import dream_native_cpu as build
from . import dream_native_pair as pair
from . import dream_native_profile as trace
from . import dream_native_tiles as tiles

BASE = Path(__file__).resolve().parents[2]


def stage(name, spec, root, native, stock, model):
    """Private runner. No submitted source or build commands are accepted."""
    control = stock / "bin/libggml-cpu.so.1"
    if name == "profile":
        folder = root / "probe"
        folder.mkdir()
        return {"trace": build.profiler(native, stock, folder)}
    if name == "trace":
        return {"profile": trace.sample(model, spec["trace"]["binary"])}
    if name == "screen":
        folder = root / "panel"
        folder.mkdir()
        kernel = tiles.compile_panel(native, stock, folder, spec["profile"])
        return {
            "kernel": kernel,
            "panel": adapt.panel.panel(
                control, folder / "bin/libggml-cpu.so.1", kernel["binary"]
            ),
        }
    if name == "validation":
        folder = root / "extension"
        folder.mkdir()
        ext = adapt.compile_followup(
            native, stock, folder, spec["profile"], spec["panel"]
        )
        return {
            "extension": ext,
            "validation": adapt.collect(
                control,
                folder / "bin/libggml-cpu.so.1",
                ext["binary"],
                spec["forecast"],
            ),
        }
    build.need(name in ("reference", "candidate"), "phase")
    reference = name == "reference"
    pin = build.LIBS["ggml-cpu"] if reference else spec["extension"]["binary"]
    return {name: pair.collect(model, pin, spec["pair-plan"], reference=reference)}


class Driver:
    """Only for this measured, pinned native build. No lease or service entry point."""

    def __init__(self, model, root):
        self.model = model.resolve(strict=True)
        self.root = root
        self.bindings = Path(os.environ["IRONMULE_GGML_BINDINGS"]).resolve(strict=True)
        self.native = self.bindings / "vendor/llama.cpp"
        self.stock = Path(os.environ["LLAMA_CPP_LIB_PATH"]).resolve(strict=True).parent
        build.need(
            os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
            and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0",
            "CPU only",
        )
        build.objects(self.stock)

    def invoke(self, name, spec):
        lib = {
            "trace": self.root / "probe/bin",
            "candidate": self.root / "extension/bin",
        }.get(name, self.stock / "bin")
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            env = {
                "HOME": temp,
                "TMPDIR": temp,
                "PATH": os.defpath,
                "PYTHONPATH": str(BASE),
                "PYTHONNOUSERSITE": "1",
                "IRONMULE_GGML_GPU_LAYERS": "0",
                "CUDA_VISIBLE_DEVICES": "-1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "IRONMULE_GGML_THREADS": "2",
                "IRONMULE_GGML_REDUCTION_TRIAL": "1",
                "IRONMULE_GGML_PACK": "0",
                "IRONMULE_PILOT": "0",
                "IRONMULE_W4": "0",
                "IRONMULE_KG": "0",
                "IRONMULE_GGML_BINDINGS": str(self.bindings),
                "LLAMA_CPP_LIB_PATH": str(lib),
                "LD_LIBRARY_PATH": str(lib),
            }
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "lab.portable_gpu.dream_native_driver",
                name,
                str(self.root),
                str(self.native),
                str(self.stock),
                str(self.model),
            ]
            out = subprocess.run(
                cmd,
                cwd=BASE,
                input=encode(spec),
                stdout=subprocess.PIPE,
                timeout=420,
                env=env,
                check=True,
            )
            data = json.loads(out.stdout)
            build.need(out.stdout == encode(data) + b"\n", "child output")
            return data


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] in ("screen", "validation"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    print(
        encode(
            stage(sys.argv[1], json.load(sys.stdin), *map(Path, sys.argv[2:]))
        ).decode()
    )
