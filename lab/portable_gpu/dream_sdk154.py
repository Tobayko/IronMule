"""Dedicated sandbox for the pinned CUDA 12.8 ABI and callback fixtures."""

import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from .dream_consumer150 import FLAGS
from .dream_match import need

FILES = {
    "dream_loss154.cpp": "938c2fa493f32803dca5b6b619731a3db42b4c739b9cc8314b4c4e5798e2562a",
    "dream_loss154.hpp": "6620102a1c82834d351eed58d386f30fc44de87c91b95b03a463321ec12026af",
}
SDK = "a895f3734252868679ec9e1c7c81a6eb467146baefa915bfbe2c915bc799cf45"


WHEELS = {
    "nvidia_cuda_cupti_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl": "ea0cb07ebda26bb9b29ba82cda34849e73c166c18162d3913575b0c9db9a6182",
    "nvidia_cuda_nvcc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl": "2d6dc36fb7cb5ac9c0b8825bc13d193c35487a315664007287d0126531238011",
    "nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl": "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
}


def extract(folder):
    """Only take the required headers and CPU library from exact local wheels."""
    from io import BytesIO
    from zipfile import ZipFile

    data = {}
    for filename, digest in WHEELS.items():
        path = folder / filename
        need(
            not path.is_symlink()
            and path.is_file()
            and path.stat().st_size <= 41 << 20,
            "missing wheel",
        )
        buf = path.read_bytes()
        need(sha(buf) == digest, "unknown wheel")
        with ZipFile(BytesIO(buf)) as z:
            for name in z.namelist():
                if name.endswith("/libcupti.so.12"):
                    key = "libcupti.so.12"
                elif name.startswith(
                    (
                        "nvidia/cuda_cupti/include/",
                        "nvidia/cuda_runtime/include/",
                        "nvidia/cuda_nvcc/include/",
                    )
                ) and name.endswith((".h", ".hpp")):
                    key = name.split("/include/")[1]
                else:
                    continue
                need(
                    key not in data
                    and not Path(key).is_absolute()
                    and ".." not in Path(key).parts,
                    "foreign SDK entry",
                )
                data[key] = z.read(name)
    need(sha(encode({k: sha(v) for k, v in data.items()})) == SDK, "unexpected SDK")
    return data


def exercise(folder):
    need(__debug__, "requires assertions")
    files = extract(folder)
    src = {k: Path(__file__).with_name(k).read_bytes() for k in FILES}
    need({k: sha(v) for k, v in src.items()} == FILES, "untrusted source")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        base = Path(temp)
        sdk = base / "sdk"
        for k, v in files.items():
            dest = sdk / k
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            dest.write_bytes(v)
        program = base / "main.cpp"
        program.write_bytes(src["dream_loss154.cpp"])
        header = base / "dream_loss154.hpp"
        header.write_bytes(src["dream_loss154.hpp"])
        out = base / "out"
        out.mkdir(mode=0o700)
        with reap.collector() as children:
            p = box.run(
                [
                    "/usr/bin/g++",
                    *FLAGS,
                    "-isystem",
                    "/sdk",
                    "/main.cpp",
                    "-c",
                    "-o",
                    "/out/batch.o",
                ],
                {"/main.cpp": program, "/sdk": sdk, "/dream_loss154.hpp": header},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        obj = out / "batch.o"
        assert list(out.iterdir()) == [obj] and obj.is_file() and not obj.is_symlink()
        out = base / "linked"
        out.mkdir(mode=0o700)
        gcc = "/usr/lib/gcc/x86_64-linux-gnu/14"
        arch = "/usr/lib/x86_64-linux-gnu"
        with reap.collector() as children:
            p = box.run(
                [
                    "/usr/bin/ld",
                    "--build-id",
                    "--eh-frame-hdr",
                    "-m",
                    "elf_x86_64",
                    "--hash-style=gnu",
                    "-dynamic-linker",
                    "/lib64/ld-linux-x86-64.so.2",
                    "-pie",
                    "-o",
                    "/out/batch",
                    arch + "/Scrt1.o",
                    arch + "/crti.o",
                    gcc + "/crtbeginS.o",
                    "-L" + gcc,
                    "-L" + arch,
                    "/batch.o",
                    "/libcupti.so.12",
                    "-lstdc++",
                    "-lm",
                    "-lubsan",
                    "-lgcc_s",
                    "-lgcc",
                    "-lc",
                    "-lgcc_s",
                    "-lgcc",
                    gcc + "/crtendS.o",
                    arch + "/crtn.o",
                ],
                {"/batch.o": obj, "/libcupti.so.12": sdk / "libcupti.so.12"},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        exe = out / "batch"
        assert list(out.iterdir()) == [exe] and exe.is_file() and not exe.is_symlink()
        compiled = sha(exe.read_bytes())
        with reap.collector() as children:
            p = box.run(
                ["/batch"],
                {"/batch": exe, "/deps/libcupti.so.12": sdk / "libcupti.so.12"},
                env={"LD_LIBRARY_PATH": "/deps"},
                timeout=120,
            )
        need(
            children == [0] and not p.stderr and sha(exe.read_bytes()) == compiled,
            "SDK execution",
        )
        return p.stdout, compiled
