"""Build a single checked C++20 placement probe inside the isolated lab."""

from time import monotonic_ns

from ironmule._experience_store import sha

from . import dream_place166 as zone
from .dream_match import need

b = zone.build
BASE_SOURCE = "ed9df9f532ed3840694b63c176233b62cba849fd1c5ad2da5d2f0f1d3fe85b49"
BASE_DRIVER = "b42e57bea1101f797e343764fdf39d8cd0522c4889e07e5ce5c84f15af5b3b19"
SOURCE = "1ca864505aa39edeaca777742ed236cd4660ce09345f3ea674cbd5b70871f732"
DRIVER = "5c80f3a59ec5e1b132ad77238f10dd25afa672a70b48d5695376c72c1a26a099"
MENU = {"stock": "stock", "lifecycle": "hook-check", "run": "hook-profile"}
EXCLUDED = "6f07ca2c22093e0f3a3fa2b63831d4a4c3aa85d6aebbeabc6c4765c5a719e72e"
IMAGES = {
    "stock": "e1d817e0c15941d20e4f502a4e7660abba31b659730c4f61e03061b8bae0c6c0",
    "lifecycle": "6b809ac2e8413e6b43e790824ff1371c8f68589c468a290112901e1a81021843",
    "run": "e508d15b20cd5ffe1bee9931c7525984b57e78f68af11e1017175c708552d852",
}
REFS = {
    "ref16601": "a34a969b14b4d292911ab432956b0c4020be622a91a425dc55618c10e3b48e19",
    "ref16607": "91a51c1b3c8c974a332df1d5a58e782f1f6ac00ce27dc3643b53b6dbdb57edd0",
    "ref16613": "cf2f7a7d160202b0abd1c83f462c73b7c760290e841706bfb7f240a74c8a1098",
    "ref16619": "71dd46ef1141701e291dbe8f5a2a9d5455bbc5344211816f84923f2ae6f81650",
}


def compile_driver(unit, headers, out, stock=False):
    need(
        __debug__
        and sha(unit.read_bytes()) == (BASE_SOURCE if stock else SOURCE)
        and unit.read_bytes() == zone.source(not stock),
        "changed driver",
    )
    b.verify(headers)
    args = [
        "/usr/bin/g++",
        *b.FLAGS,
        *b.INCLUDES,
        "-std=gnu++20",
        *b.SAN,
        "-c",
        "/main.cpp",
        "-o",
        "/out/batch.o",
    ]
    stdout, elapsed = b.invoke(args, {"/headers": headers, "/main.cpp": unit}, out)
    need(not stdout, "compiler output")
    result = b.outcome(out, "batch.o", elapsed)
    need(result["digest"] == (BASE_DRIVER if stock else DRIVER), "unbound driver")
    return result


def link(build, driver, repack, out, stage):
    need(
        __debug__
        and sha(driver.read_bytes()) == (BASE_DRIVER if stage == "stock" else DRIVER),
        "unbound coordinator",
    )
    name = MENU[stage]
    need(
        (repack is None and name == "stock")
        or (
            repack is not None
            and name != "stock"
            and sha(repack.read_bytes()) == b.OBJECTS[name]
        ),
        "unknown hook",
    )
    objects = b.hook.native.objects(build)
    base = (build / "bin/libggml-base.so.1").resolve(strict=True)
    if repack is not None:
        objects["repack.cpp.o"] = repack
    inp = {"/arg" + str(i) + ".o": p for i, p in enumerate([*objects.values(), driver])}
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
        *inp,
        "-rpath",
        "/libs",
        "/libs/libggml-base.so.1",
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
    stdout, elapsed = b.invoke(args, {**inp, "/libs/libggml-base.so.1": base}, out)
    need(not stdout, "linker output")
    linked = b.outcome(out, "bench", elapsed)
    need(linked["digest"] == IMAGES[stage], "changed image")
    return linked


def verify(refs):
    need(
        not refs.is_symlink()
        and {
            f.name: (f.stat().st_size, sha(f.read_bytes()))
            if f.is_file() and not f.is_symlink()
            else None
            for f in refs.iterdir()
        }
        == {
            "ref" + str(seed): ((6 * n + 4) * 8 * 512 * 4, REFS["ref" + str(seed)])
            for seed, n, _ in zone.CASES
        },
        "foreign reference",
    )


def execute(stage, exe, base, menu, refs, retain):
    digest = IMAGES[stage]
    need(
        __debug__
        and sha(exe.read_bytes()) == digest
        and menu.read_bytes() == zone.schedule(stage)
        and sha(base.read_bytes()) == b.hook.native.LIBS["ggml-base"],
        "unbound experiment",
    )
    create = stage == "stock"
    mounts = {"/schedule": menu, "/bench": exe, "/libs/libggml-base.so.1": base}
    if create:
        refs.mkdir(mode=0o700)
    else:
        verify(refs)
        mounts["/refs"] = refs
    then = monotonic_ns()
    with b.reap.collector() as children:
        result = b.box.run(["/bench"], mounts, refs if create else None, timeout=125)
    elapsed = monotonic_ns() - then
    retain(result.stdout, result.stderr, children)
    need(
        children == [0]
        and result.stderr == b"repack: repack tensor  with q4_K_8x8\n"
        and sha(exe.read_bytes()) == digest,
        "unexpected transport",
    )
    verify(refs)
    zone.parse(result.stdout, stage)
    return result.stdout, elapsed
