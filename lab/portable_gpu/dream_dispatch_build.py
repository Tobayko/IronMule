"""Compile diagnostic workers from verified upstream headers into a fresh lab."""

import shutil
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_dispatch_codegen as code
from . import dream_tile_build as frozen
from .dream_match import need

lab = frozen.lab


def compile_workers(tree, folder):
    need(
        folder.absolute() == folder.resolve()
        and not folder.resolve().is_relative_to(tree.resolve()),
        "compiler output path",
    )
    files = lab._headers(tree)
    folder.mkdir(mode=0o700, exist_ok=False)
    for k, data in files.items():
        dest = folder / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    stock = files[lab.TARGET]
    flags = [Path(shutil.which("nvcc")).resolve(), *lab.SERVICE_FLAGS, lab.WORKER.name]
    for mode in code.MODES:
        h = code.traced(stock, mode)
        w = code.program(mode)
        (folder / lab.TARGET).write_bytes(h)
        (folder / lab.WORKER.name).write_bytes(w)
        (folder / (mode + ".cuh")).write_bytes(h)
        (folder / (mode + ".cu")).write_bytes(w)
        for ext in ("cubin", "bin", "ptx"):
            option = [] if ext == "bin" else ["--" + ext]
            lab._run([*flags, *option, "-o", mode + "." + ext], folder, timeout=170)


def attest(tree, folder, baseline, previous):
    stock = lab._headers(tree)[lab.TARGET]
    native = (baseline / "stock.cubin").read_bytes()
    need(sha(native) == previous["arms"]["stock"]["native"], "changed stock")
    controls = code.gen.pair.profile_mmq._code(native, 16)
    old = {v["code"] for v in previous["arms"].values()}
    tool = Path(shutil.which("objcopy")).resolve()
    arms = {}
    for mode in code.MODES:

        def read(ext, mode=mode):
            f = folder / (mode + "." + ext)
            need(
                f.is_file() and not f.is_symlink() and 0 < f.stat().st_size < 8 << 20,
                "worker input",
            )
            return f.read_bytes()

        header = code.traced(stock, mode)
        worker = code.program(mode)
        need(read("cuh") == header and read("cu") == worker, "unexpected source")
        image = read("cubin")
        sections = code.gen.pair.profile_mmq._code(image, 16)
        digest = frozen.verify(sections, controls, mode)
        need(digest not in old, "timing kernel masquerades as diagnostic")
        ptx = read("ptx")
        ops = frozen.instructions(ptx, mode)
        body = ptx.split(b".entry _Z12im_width_mmq")[1].split(b".entry ")[0]
        sites = 2 + int(mode.endswith("8"))
        need(
            all(
                body.count(k) == sites
                for k in (b"atom.global.add.u32", b"im91_words", b"im91_epoch")
            ),
            "lost observation",
        )
        fatbin = lab._run(
            [
                tool,
                "-O",
                "binary",
                "--only-section=.nv_fatbin",
                mode + ".bin",
                "/dev/stdout",
            ],
            folder,
        )
        embedded = code.gen.bounded._embedded(fatbin, image)
        arms[mode] = {
            "header": sha(header),
            "worker": sha(worker),
            "binary": sha(read("bin")),
            "native": sha(image),
            "code": digest,
            "embedded": embedded,
            "sites": sites,
            "ptx": ops,
            "parent_code": previous["arms"][mode]["code"],
            **frozen.resources(image, code.gen.SYMBOL),
        }
    need(len({r["code"] for r in arms.values()}) == 4, "cross-arm overlap")
    return {
        "arms": arms,
        "flags": list(lab.SERVICE_FLAGS),
        "headers": lab.HEADERS,
        "device": False,
        "timing_eligible": False,
        "stock_preserved": len(controls),
    }
