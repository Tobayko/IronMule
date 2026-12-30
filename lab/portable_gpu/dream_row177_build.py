"""Fixed GGML CPU diagnostic. Do not mount live inputs in the worker."""

from time import monotonic_ns

from ironmule._experience_store import sha

from . import dream_stream169 as previous
from .dream_match import need

old = previous.old
libraries = previous.libraries
SOURCE = "ad295fa45ce0be0bab640ed68e9af234e32d50d0cd206c19138ecfbdc5aba787"
OBJECT = "49a3b0a1c62aa079cd341c64c07ad6ba65a45af419d963f157c203502730eccc"
IMAGE = "eedba3c1154a0f42c9bbe2c0bc854332224a578045c67b61ca93c125e1f0ae69"
PLAN = "3aad3f5c4a69c677a80491b6e3bee4944ecdf9e45c47acb318cab3a27349ecad"


def compile_unit(src, headers, dest):
    need(
        __debug__ and sha(src.read_bytes()) == SOURCE,
        "unknown driver",
    )
    old.verify(headers)
    args = [
        "/usr/bin/g++",
        *old.FLAGS,
        *old.INCLUDES,
        "-std=gnu++20",
        "-fno-fast-math",
        *old.SAN,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        "/main.cpp",
        "-o",
        "/out/batch.o",
    ]
    data, elapsed = old.invoke(args, {"/headers": headers, "/main.cpp": src}, dest)
    need(not data, "compiler output")
    obj = old.outcome(dest, "batch.o", elapsed)
    need(obj["digest"] == OBJECT, "different build")
    return obj


def link(build, unit, dest):
    need(__debug__ and sha(unit.read_bytes()) == OBJECT, "unexpected object")
    libs = libraries(build)
    gcc = "/usr/lib/gcc/x86_64-linux-gnu/14"
    arch = "/usr/lib/x86_64-linux-gnu"
    args = [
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
        "/out/bench",
        arch + "/Scrt1.o",
        arch + "/crti.o",
        gcc + "/crtbeginS.o",
        "-L" + gcc,
        "-L" + arch,
        "/main.o",
        *libs,
        "-lgomp",
        "-lpthread",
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
    ]
    data, elapsed = old.invoke(args, {"/main.o": unit, **libs}, dest)
    need(not data, "linker output")
    image = old.outcome(dest, "bench", elapsed)
    need(image["digest"] == IMAGE, "different build")
    return image


def execute(build, exe, menu, retain):
    need(
        __debug__ and sha(menu.read_bytes()) == PLAN and sha(exe.read_bytes()) == IMAGE,
        "unbound session",
    )
    mounts = {"/schedule": menu, "/bench": exe, **libraries(build)}
    then = monotonic_ns()
    with old.reap.collector() as children:
        result = old.box.run(
            ["/bench"],
            mounts,
            env={"LD_LIBRARY_PATH": "/libs", "OMP_NUM_THREADS": "1"},
            timeout=120,
        )
    elapsed = monotonic_ns() - then
    retain(result.stdout, result.stderr, children)
    need(
        children == [0]
        and not result.stderr
        and sha(exe.read_bytes()) == IMAGE
        and sha(menu.read_bytes()) == PLAN,
        "unexpected transport",
    )
    return result.stdout, elapsed
