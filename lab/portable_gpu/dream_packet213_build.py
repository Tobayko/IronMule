"""One private CPU diagnostic with a fixed GGML microbench, no runtime dispatch."""

from time import monotonic_ns

from ironmule._experience_store import sha

from . import dream_ggml161_build as old
from . import dream_packet213 as plan
from .dream_match import need

SOURCE = "8478a38957f7a6a28c5d5bb11a95fc89dcbd9f3e965319f0d621075d6d980b53"
OBJECTS = {
    "checked": "c7ef5754371f40f888f304186587358a998a0e7a2ebd7ef81df4d771e0e08e03",
    "native": "0b966365d6b2a8efb5eb98e52034acb9c367095b963afb2ad32f9fe8c52881e0",
}
IMAGES = {
    "checked": "bb7b830100351aaaff59e9e48a360c8e4041437f04dfaae909f5ff47aafe1746",
    "native": "c51bef61d5a20c4845b0df96bb313e49a0b0783cc465e5f5fa639985b3c37166",
}

libraries = plan.old.libraries


def compile_unit(src, headers, dest, mode):
    need(
        __debug__ and mode in ("checked", "native") and sha(src.read_bytes()) == SOURCE,
        "unknown driver",
    )
    old.verify(headers)
    # Invoke each tool directly. No compiler children in the sandbox.
    flags = [f for f in old.FLAGS if f != "-march=native"]
    args = [
        "/usr/libexec/gcc/x86_64-linux-gnu/14/cc1plus",
        "-quiet",
        "-imultiarch",
        "x86_64-linux-gnu",
        "-march=x86-64",
        "-mtune=generic",
        *flags,
        *old.INCLUDES,
        "-std=gnu++20",
        "-fno-fast-math",
        *(old.SAN if mode == "checked" else []),
        "/main.cpp",
        "-dumpbase",
        "main.cpp",
        "-o",
        "/out/batch.s",
    ]
    asm = dest.with_name(dest.name + "-assembly")
    data, elapsed = old.invoke(args, {"/headers": headers, "/main.cpp": src}, asm)
    need(not data, "compiler output")
    record = old.outcome(asm, "batch.s", elapsed)
    data, second = old.invoke(
        ["/usr/bin/as", "--64", "-o", "/out/batch.o", "/asm/batch.s"],
        {"/asm": asm},
        dest,
    )
    need(not data, "assembler output")
    obj = old.outcome(dest, "batch.o", elapsed + second)
    obj["assembly"] = record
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


def execute(build, exe, menu, stage, retain, ranks, proof):
    need(stage == "check", "legacy timing transport retired")
    mode = "checked" if stage == "check" else "native"
    need(
        __debug__
        and menu.read_bytes() == plan.schedule(ranks, proof, stage)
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
