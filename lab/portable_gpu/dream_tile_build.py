"""Offline compiler controls for a 2 x 2 CTA width and copy ablation on SM86."""

import shutil
import struct
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_tile_codegen as gen
from . import profile_live_binding as binding
from .dream_match import need

lab = gen.pair.layout_lab
MODES = ("stock", gen.BASE, *gen.MODES)
REF = gen.harness.pair.CODES


def source(stock, mode):
    need(mode in MODES, "unknown build")
    if mode in gen.MODES:
        return gen.generate(stock, mode), gen.program(mode)
    return (
        stock if mode == "stock" else gen.pair.generate(stock)
    ), gen.harness.program(mode)


def verify(code, controls, mode, integrated=False):
    """Check all native stock kernels and the independent J8 symbol."""
    need(
        mode in gen.MODES and len(controls) == (128 if integrated else 3),
        "control count",
    )
    extra = {gen.SYMBOL: code.get(gen.SYMBOL)}
    value = extra[gen.SYMBOL]
    need(
        value and value not in {*controls.values(), *REF.values(), binding.J8},
        "unchanged width code",
    )
    if integrated:
        extra[binding.live.SYMBOL] = binding.J8
    need(
        not controls.keys() & extra.keys() and code == {**controls, **extra},
        "device code drift",
    )
    return value


def instructions(raw, mode):
    need(mode in gen.MODES, "unknown PTX")
    marker = b".entry " + gen.SYMBOL.removeprefix(".text.").encode() + b"("
    need(raw.count(marker) == 1, "missing specialization")
    body = raw.split(marker)[1].split(b".entry ")[0]
    ext = int(mode.endswith("8"))
    loads = (2 + 2 * ext) * int(mode.startswith("async"))
    ops = (
        "mma.sync.aligned.m16n8k32",
        "cp.async.cg",
        "cp.async.commit_group",
        "cp.async.wait_group 0",
        "bar.sync",
        "ld.local",
        "st.local",
    )
    counts = [body.count(op.encode()) for op in ops]
    need(
        counts == [16 + 8 * ext, loads, loads, loads, 4 + 4 * ext, 0, 0],
        "PTX phases or MMA geometry",
    )
    return dict(zip(ops, counts, strict=True))


def resources(image, symbol):
    # _code must already have validated the native image and its section table.
    table = struct.unpack_from("<Q", image, 40)[0]
    size, n, names = struct.unpack_from("<HHH", image, 58)
    base = struct.unpack_from("<Q", image, table + names * size + 24)[0]
    for i in range(n):
        pos = table + i * size
        off = base + struct.unpack_from("<I", image, pos)[0]
        if image.startswith(symbol.encode() + b"\x00", off):
            return {
                "registers": image[pos + 47],
                "bytes": struct.unpack_from("<Q", image, pos + 32)[0],
            }
    raise ValueError("no named kernel")


def compile_units(tree, folder, *, combined=False):
    """Build from verified inputs into a new private directory. No GPU execution."""
    folder = folder.absolute()
    need(
        folder.resolve() == folder and not folder.is_relative_to(tree.resolve()),
        "unsafe build root",
    )
    headers = lab._headers(tree)
    stock = headers[lab.TARGET]
    compiler = Path(shutil.which("nvcc")).resolve()
    folder.mkdir(mode=0o700, exist_ok=False)
    for k, data in headers.items():
        dest = folder / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    target = (
        Path(binding.layout.TARGET).relative_to("ggml")
        if combined
        else Path(lab.WORKER.name)
    )
    if combined:
        need(
            (tree / binding.layout.TARGET).read_bytes() == binding.layout._STOCK,
            "changed Q4 unit",
        )
        (folder / target).parent.mkdir()
        (folder / target).write_bytes(binding.layout._STOCK)
    flags = [compiler, *lab.SERVICE_FLAGS, str(target)]
    for mode in ("stock", *gen.MODES) if combined else MODES:
        if combined:
            header = stock if mode == "stock" else gen.combined(stock, mode)
            exts = ("cubin",)
        else:
            header, worker = source(stock, mode)
            (folder / target).write_bytes(worker)
            exts = ("cubin", "bin", "ptx")
        (folder / lab.TARGET).write_bytes(header)
        for ext in exts:
            option = [] if ext == "bin" else ["--" + ext]
            lab._run([*flags, *option, "-o", mode + "." + ext], folder, timeout=210)


def isolated(tree, folder):
    stock = lab._headers(tree)[lab.TARGET]
    tool = Path(shutil.which("objcopy")).resolve()
    arms = {}
    for mode in MODES:
        header, worker = source(stock, mode)
        native = (folder / (mode + ".cubin")).read_bytes()
        code = gen.pair.profile_mmq._code(native, 16)
        ptx = (folder / (mode + ".ptx")).read_bytes()
        if mode == "stock":
            controls = code
            digest = code["routed"]
        elif mode == gen.BASE:
            digest = gen.pair._verify(code, controls)
        else:
            digest = verify(code, controls, mode)
        if mode in REF:
            need(digest == REF[mode], "unexpected reference")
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
        embedded = gen.bounded._embedded(fatbin, native)
        data = {
            "worker": sha(worker),
            "header": sha(header),
            "code": digest,
            "native": sha(native),
            "embedded": embedded,
        }
        if mode in gen.MODES:
            data.update(body=instructions(ptx, mode), **resources(native, gen.SYMBOL))
        arms[mode] = data
    need(
        len({a["code"] for a in arms.values()}) == len(MODES),
        "duplicate specialization",
    )
    version = lab._run(["nvcc", "--version"], folder).decode().splitlines()[-1]
    return {
        "arms": arms,
        "nvcc": version,
        "flags": list(lab.SERVICE_FLAGS),
        "headers": lab.HEADERS,
        "device": False,
    }


def integrated(tree, folder, report):
    stock = lab._headers(tree)[lab.TARGET]
    original = (folder / "stock.cubin").read_bytes()
    need(sha(original) == binding.STOCK, "wrong control")
    controls = gen.pair.profile_mmq._code(original, 8)
    arms = {}
    for mode in gen.MODES:
        native = (folder / (mode + ".cubin")).read_bytes()
        code = gen.pair.profile_mmq._code(native, 8)
        digest = verify(code, controls, mode, True)
        need(digest == report["arms"][mode]["code"], "different integrated code")
        arms[mode] = {
            "native": sha(native),
            "code": digest,
            "header": sha(gen.combined(stock, mode)),
        }
    return {
        "stock": binding.STOCK,
        "j8": binding.J8,
        "unchanged": len(controls),
        "arms": arms,
        "device": False,
    }
