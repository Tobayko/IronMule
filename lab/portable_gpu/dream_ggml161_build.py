"""Private, source-pinned Linux GGML diagnostic, no production linkage."""

from time import monotonic_ns

from ironmule._experience_store import encode, sha

from . import dream_ggml161 as hook
from . import dream_ggml162 as trace
from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from .dream_match import need

FLAGS = hook.native.FLAGS
SAN = ["-fsanitize=undefined,bounds", "-fno-sanitize-recover=all"]
INCLUDES = [
    "-I/headers",
    "-I/headers/ggml",
    "-I/headers/ggml/src",
    "-I/headers/ggml/src/ggml-cpu",
    "-I/headers/ggml/include",
]
SOURCES = {
    "stripe.cpp": "5c42e029359a6aaaa584918e51e90c9cc86dc70ca1f957f75d95b62dc2c2a1d7",
    "main.cpp": "d8f85482f7555b96b0ff6ae3eeb7ee0fbf7982db787687aa90cf494abfe3a95f",
    "hook.cpp": "b86279a69ef15ceb613e8dca6f1f9658ba8333be268d03f03072a673764e3ae5",
}
LOCAL = {
    "dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
    "dream_ggml161.hpp": "5810103088f3af317d976cbf8655d67fa2cd0551e1c7c35848ada9c5fb71caac",
}
OBJECTS = {
    "driver-check": "19d24c146fb2821abe6e76717448c483f2ee53d8cfae1d37c697aa77fec37dab",
    "hook-check": "564fa6ec74e92db731981c7cce07bfd0b8ddee826fa4bbb1894bc4e48a03d762",
    "hook-profile": "9c2860a91ca7c3415a63383c2cac6fef5fbfc22a837f69ed4f9be0389e53db66",
    "stripe-check": "d94fbe521f88e0764a6313f26fca08858bd0a0237a848c60073d3b946534d241",
    "stripe-release": "c8297981829bddd9d292825229a30baca0d7fa55234fd100e898185b850a598b",
    "old": "e9d92c87571359a93b8e1b755782d4a9f5778f62d59385dc6875e4d1de793178",
}
IMAGES = {
    "stock": "52911816724902e376863e46f8ec3f528ca5fdc79250a4a4fbfb739b2336e5a1",
    "old": "28d848df558d539bf0bd2dd06ae0cff378d5ff35604094cf9c4de9b73e462e2e",
    "hook-check": "9a46bc54167c1a77aa2e35f4102c1d9ea23185fe1e93f81d5b39a0af8bed8459",
    "hook-profile": "7c7a46583c061ff7bcf0bc513edd94dd60538e6ec26dade629f595b52cddd855",
    "stripe-check": "8cb1eef613bd862f9d6b251fcf61126eba15e28cd2a465578d116111c7044ff7",
    "stripe-release": "1445c7e50706dbc78eb80af274e950a9c664ca3db650c003c7c3ecff9e2df87a",
}
REFS = {
    "stock": {
        "ref16101": "1aa9462ffb80a4ee944c4b1a388dfc4774c5d3932cc6560c59ad153a670cd6b3",
        "ref16103": "b931e13f434e0cc2349a671128e09598edf16787370836b4c54b40921a09f984",
        "ref16109": "212d81621ce2dda26f44a7527d64dbb5a371a8e0963fc6bf07a9204e96f40cf4",
    },
    "fresh": {
        "ref16301": "45c7d33f5ff0b346a19373b1bead8f0c90fc253e45b0869d0e1eabdb100ad77a",
        "ref16307": "384765964096b48229f493979bc09d9fb9b4b8fd72ae0bed6d89cc26d8725d1c",
        "ref16319": "21349d86628d3c86875d501d4ff42e426ab0bcdf5dda27670cafec8b2250d220",
    },
}
MENU = {
    "fresh": "stock",
    "validation": "stripe-check",
    "ablation": "stripe-release",
    "check": "hook-check",
    "stock": "stock",
    "old": "old",
}


def verify(folder):
    digests = {}
    for f in folder.rglob("*"):
        need(not f.is_symlink(), "unsafe include")
        if f.is_file():
            digests[str(f.relative_to(folder))] = sha(f.read_bytes())
    need(
        {k: digests.pop(k, None) for k in LOCAL} == LOCAL
        and sha(encode(digests)) == hook.INCLUDES,
        "unexpected includes",
    )


def invoke(argv, mounts, out=None):
    if out is not None:
        out.mkdir(mode=0o700)
    then = monotonic_ns()
    with reap.collector() as children:
        result = box.run(argv, mounts, out, timeout=125)
    elapsed = monotonic_ns() - then
    need(children == [0] and not result.stderr, "unclean sandbox")
    return result.stdout, elapsed


def outcome(out, name, elapsed):
    obj = out / name
    need(
        list(out.iterdir()) == [obj] and not obj.is_symlink() and obj.is_file(),
        "unexpected output",
    )
    return {"digest": sha(obj.read_bytes()), "ns": elapsed, "bytes": obj.stat().st_size}


def compile_unit(unit, headers, out, checked):
    need(
        __debug__
        and type(checked) is bool
        and sha(unit.read_bytes()) == SOURCES.get(unit.name),
        "unbound source",
    )
    verify(headers)
    args = [
        "/usr/bin/g++",
        *FLAGS,
        *INCLUDES,
        "-std=gnu++20",
        *(SAN if checked else []),
        "-c",
        "/main.cpp",
        "-o",
        "/out/batch.o",
    ]
    stdout, elapsed = invoke(args, {"/headers": headers, "/main.cpp": unit}, out)
    need(not stdout, "compiler output")
    return outcome(out, "batch.o", elapsed)


def link(build, driver, repack, out):
    need(__debug__, "requires assertions")
    need(sha(driver.read_bytes()) == OBJECTS["driver-check"], "unbound coordinator")
    name = "stock"
    if repack is not None:
        digest = sha(repack.read_bytes())
        matches = [k for k in IMAGES if OBJECTS.get(k) == digest]
        need(len(matches) == 1, "unbound repack")
        name = matches[0]
    objects = hook.native.objects(build)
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
    stdout, elapsed = invoke(args, {**inp, "/libs/libggml-base.so.1": base}, out)
    need(not stdout, "linker output")
    linked = outcome(out, "bench", elapsed)
    need(linked["digest"] == IMAGES[name], "different executable")
    return linked


def execute(exe, digest, base, menu, refs, create, retain):
    need(
        __debug__
        and sha(exe.read_bytes()) == digest
        and sha(base.read_bytes()) == hook.native.LIBS["ggml-base"],
        "unverified image",
    )
    stage = admit(digest, menu.read_bytes(), create)
    expected = REFS[
        "fresh" if stage in ("fresh", "validation", "ablation") else "stock"
    ]
    if not create:
        need(
            not refs.is_symlink()
            and {
                p.name: sha(p.read_bytes())
                if p.is_file() and not p.is_symlink()
                else None
                for p in refs.iterdir()
            }
            == expected,
            "foreign reference",
        )
    mounts = {"/schedule": menu, "/bench": exe, "/libs/libggml-base.so.1": base}
    if create:
        refs.mkdir(mode=0o700)
    else:
        mounts["/refs"] = refs
    then = monotonic_ns()
    with reap.collector() as children:
        result = box.run(["/bench"], mounts, refs if create else None, timeout=125)
    elapsed = monotonic_ns() - then
    retain(result.stdout, result.stderr, children)
    need(children == [0], "unexpected child status")
    need(
        result.stderr == b"repack: repack tensor  with q4_K_8x8\n"
        and sha(exe.read_bytes()) == digest,
        "missing repack confirmation or unexpected diagnostic",
    )
    need(
        {
            p.name: sha(p.read_bytes()) if p.is_file() and not p.is_symlink() else None
            for p in refs.iterdir()
        }
        == expected,
        "changed reference",
    )
    trace.parse(result.stdout, stage)
    return result.stdout, elapsed


def admit(digest, menu, create):
    matches = [
        name
        for name, exe in MENU.items()
        if digest == IMAGES[exe]
        and trace.schedule(name).encode() == menu
        and create is (exe == "stock")
    ]
    need(len(matches) == 1, "unregistered graph or schedule")
    return matches[0]
