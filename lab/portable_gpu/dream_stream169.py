"""One private CPU diagnostic with a fixed GGML GEMV, no runtime dispatch."""

from time import monotonic_ns

from ironmule._experience_store import sha

from . import dream_ggml161_build as old
from .dream_match import need

SOURCE = "a4dada05842b478ac3fb23ffa30a911577acb3017d901deb926a9efe8942e966"
OBJECTS = {
    "checked": "02c3e36fb4f653c9c7a96ec10e48c9562a5371cab80ec57b7d1384348ca678cb",
    "native": "f3682cd57f38383baa9dfd29cc4196e1bc2b294d2cfb4fda89a802028f48ae2b",
}
IMAGES = {
    "checked": "bb548a74438edb24fd93eb450ffa971342cd31464a2eed51e1c04ba19a78edc9",
    "native": "823daed5e773ed77990fc8d69a567c00d86f2a4ab0e8b960fe436204d8c27e41",
}
CASES = {
    "check": ((16901, 67, 0), (16903, 115, 1)),
    "fit": ((16911, 110, 0), (16913, 89, 0), (16917, 105, 0), (16919, 117, 0)),
    "blind": (
        (16923, 93, 0),
        (16927, 109, 0),
        (16931, 121, 0),
        (16937, 99, 0),
        (16943, 110, 1),
        (16949, 88, 1),
        (16951, 103, 1),
        (16957, 119, 1),
    ),
}


def triples(case, distinct):
    kinds = "B" if distinct else "BHD"
    for j in range(len(kinds)):
        arm = kinds[(case + j) % len(kinds)]
        for k in range(2):
            order = (case + k + kinds.index(arm)) % 2
            yield (
                ("X" if distinct else arm),
                order,
                arm + "AA" if order else "A" + arm + "A",
            )


def plan(stage):
    for i, (seed, n, d) in enumerate(CASES[stage]):
        if stage == "check":
            seq = "AB" if d else "ABHD"
        else:
            seq = "".join(a * 2 for _, _, s in triples(i, d) for a in s)
        yield seed, n, d, seq


def schedule(stage):
    return "".join(f"{seed} {n} {d} {s}\n" for seed, n, d, s in plan(stage)).encode()


def libraries(build):
    paths = {}
    for name in ("ggml-cpu", "ggml-base"):
        f = "lib" + name + ".so.1"
        path = (build / "bin" / f).resolve(strict=True)
        need(sha(path.read_bytes()) == old.hook.native.LIBS[name], "unbound GGML")
        paths["/libs/" + f] = path
    return paths


def compile_unit(src, headers, dest, mode):
    need(
        __debug__ and mode in ("checked", "native") and sha(src.read_bytes()) == SOURCE,
        "unknown driver",
    )
    old.verify(headers)
    args = [
        "/usr/bin/g++",
        *old.FLAGS,
        *old.INCLUDES,
        "-std=gnu++20",
        "-fno-fast-math",
        *(old.SAN if mode == "checked" else []),
        "-c",
        "/main.cpp",
        "-o",
        "/out/batch.o",
    ]
    data, elapsed = old.invoke(args, {"/headers": headers, "/main.cpp": src}, dest)
    need(not data, "compiler output")
    obj = old.outcome(dest, "batch.o", elapsed)
    need(obj["digest"] == OBJECTS[mode], "different build")
    return obj


def link(build, unit, dest, mode):
    need(__debug__ and sha(unit.read_bytes()) == OBJECTS[mode], "unexpected object")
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
    need(image["digest"] == IMAGES[mode], "different build")
    return image


def execute(build, exe, menu, stage, retain):
    mode = "checked" if stage == "check" else "native"
    need(
        __debug__
        and menu.read_bytes() == schedule(stage)
        and sha(exe.read_bytes()) == IMAGES[mode],
        "unbound session",
    )
    mounts = {"/schedule": menu, "/bench": exe, **libraries(build)}
    then = monotonic_ns()
    with old.reap.collector() as children:
        result = old.box.run(
            ["/bench"], mounts, env={"LD_LIBRARY_PATH": "/libs"}, timeout=120
        )
    elapsed = monotonic_ns() - then
    retain(result.stdout, result.stderr, children)
    need(
        children == [0] and not result.stderr and sha(exe.read_bytes()) == IMAGES[mode],
        "unexpected transport",
    )
    return result.stdout, elapsed
