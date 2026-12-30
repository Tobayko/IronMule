"""Reversible, compile-only SM86 binding for bounded J8 and the isolated J16.

Keep the prefix build intact. Write the new editor next to the four original
prefix modules in a separate build directory. Never replace profile_binding.py.
No selection, service permission or provider operations live in this module.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ironmule import layout_codegen as layout
from ironmule._experience_store import sha

from . import (
    layout_lab,
    profile_fixed,
    profile_mmq,
    profile_overlap,
    profile_pair,
    profile_pair_panel,
    profile_trial,
    profile_y_copy,
    profile_y_panel,
)

HEADER = "27bca828fe875a0065ac7173883868dc7135389626e394fed45b63bfa1adbd63"
UNIT = "8de51785724a1d58e92f2c629831eb4103d02d72db83263fbcf686a1fac9e9f2"
OLD_UNIT = "63470b4838167a2753740c6da1112455c88d684444b6dee0ab951c31f73db0b4"
STOCK = "1b1a68d70e9559d5fc65ad8512b761dd6316671887fcf6e429496c49252896af"
J8 = "a0830bd94d99a8919da779126c8de1564dfb0863d2b5b3559b526d856733323a"
J8_HEADER = "78059bf1e33b307780ede56007eda922d24e2f7c6c4a5cc3280ede9d92f42ce9"
NATIVE = "4969974f206726892b254ad3ce888d1bba7a1a853117e52b2c5501e43add5504"
EDITOR = "profile_y_native.py"


def _need(condition, reason):
    if not condition:
        raise ValueError(f"unverified bounded service unit ({reason})")


def combined(stock):
    """Keep distinct kernels. Only the J8 wrapper may use the bounded helper."""
    profile_trial.prefix_sources()
    j8 = profile_y_copy.specialize(profile_fixed.generate(stock))
    _need(sha(j8) == J8_HEADER, "J8 header")
    j16 = profile_pair.generate(stock)
    declaration = b"struct mmq_args {"
    start = stock.index(declaration)
    kernel = j16[start : j16.index(declaration)]
    guard = profile_pair._launch().encode()
    _need(
        j16[:start] == stock[:start]
        and kernel.count(b"im_fixed_mmq") == 1
        and j16.replace(kernel, b"", 1).replace(guard, b"", 1) == stock,
        "J16 source",
    )
    dispatch = (
        profile_fixed._launch().replace("im_fixed_mmq", "im_bounded_mmq").encode()
    )
    _need(j8.count(dispatch) == j8.count(declaration) == 1, "J8 dispatch")
    source = j8.replace(declaration, kernel + declaration).replace(
        dispatch, dispatch + guard
    )
    _need(
        sha(source) == HEADER
        and source.replace(kernel, b"", 1).replace(guard, b"", 1) == j8
        and source.count(b"im_bounded_mmq<8>") == source.count(b"im_fixed_mmq<16>") == 1
        and source.count(b"IRONMULE_FIXED_SUBMITTED();") == 1
        and source.count(b"IRONMULE_FIXED_PAIR_SUBMITTED();") == 1,
        "combined header",
    )
    return source


def sources():
    """Generate an independent editor. Every older marker remains rollback-only."""
    # In a sealed service archive the four generated prefix modules live
    # beside this generator. Accept only the independently pinned complete
    # overlay. A source checkout still has to generate it from old templates.
    if (Path(profile_pair.__file__).resolve().parent == Path(__file__).resolve().parent
            and profile_trial.profile_repeat.CELLS == 198):
        overlay = {p.name: p.read_bytes() for p in profile_trial.prefix_sources()[:4]}
    else:
        overlay = profile_overlap.panel_sources(with_binding=True)
    text = overlay["profile_binding.py"].decode()
    once = profile_mmq._once
    text = once(
        text, "the J=8 and J=16 MMQ fixed-K kernels", "bounded J8 and fixed J16"
    )
    text = once(text, profile_trial.PREFIX_HEADER, HEADER)
    text = once(
        text,
        "_RETIRED = {",
        '_RETIRED = {\n    b"'
        + profile_trial.PREFIX_HEADER
        + '":\n        "'
        + OLD_UNIT
        + '",',
    )
    text = once(text, "from . import profile_pair", "from . import profile_y_binding")
    text = once(text, "profile_pair.combined(", "profile_y_binding.combined(")
    return {**overlay, EDITOR: text.encode()}


def checked(editor):
    """Require the actual pinned five-file overlay before using its build hooks."""
    files = profile_trial.prefix_sources()[:4]
    paths = [*files, Path(editor.__file__)]
    source = sources()
    _need(
        len({p.resolve().parent for p in paths}) == 1
        and {p.name for p in paths} == set(source)
        and all(not p.is_symlink() and p.read_bytes() == source[p.name] for p in paths)
        and editor.HEADER == HEADER
        and sha(editor._UNIT) == UNIT
        and editor._RETIRED.get(profile_trial.PREFIX_HEADER.encode()) == OLD_UNIT
        and HEADER.encode() not in editor._RETIRED,
        "binding editor",
    )
    return editor


def verify(stock, native, fatbin):
    """Compare native code extracted from the linked single-unit shared object."""
    _need(sha(stock) == STOCK, "stock control")
    image = profile_y_copy._embedded(fatbin, native)
    controls = profile_mmq._code(stock, 8)
    candidate = profile_mmq._code(native, 8)
    additions = {
        profile_y_copy.SYMBOL: J8,
        profile_pair.SYMBOL: profile_pair_panel.CODES[profile_pair.MODE],
    }
    _need(
        len(controls) == 128
        and not (controls.keys() & additions.keys())
        and not (set(controls.values()) & set(additions.values()))
        and candidate == {**controls, **additions},
        "device code",
    )
    _need(image == NATIVE, "unexpected SM86 image")
    return {
        "stock": STOCK,
        "embedded": image,
        "fatbin": sha(fatbin),
        "j8": additions[profile_y_copy.SYMBOL],
        "j16": additions[profile_pair.SYMBOL],
        "unchanged": len(controls),
    }


def build(editor, tree, destination):
    """Compile and link one instrumented Q4_K unit in a fresh disposable tree."""
    checked(editor)
    headers = layout_lab._headers(tree)
    _need(Path(tree, layout.TARGET).read_bytes() == layout._STOCK, "upstream unit")
    profile_y_panel.frames.checked(
        Path(profile_y_copy.__file__), profile_y_panel.GENERATOR
    )
    compiler, objcopy = shutil.which("nvcc"), shutil.which("objcopy")
    _need(compiler and objcopy, "compiler tools")
    root = Path(destination).absolute()
    _need(
        root.resolve() == root and not root.is_relative_to(Path(tree).resolve()),
        "build path",
    )
    root.mkdir(mode=0o700, exist_ok=False)
    cwd = root / "ggml"
    for name, data in headers.items():
        dest = cwd / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    target = root / layout.TARGET
    target.parent.mkdir()
    target.write_bytes(layout._STOCK)
    run = layout_lab._run
    flags = [
        Path(compiler).resolve(),
        *layout_lab.SERVICE_FLAGS,
        str(target.relative_to(cwd)),
    ]
    version = run([flags[0], "--version"], cwd, timeout=15).decode().splitlines()[-1]
    run([*flags, "--cubin", "-o", "stock.cubin"], cwd, timeout=180)
    stock = (cwd / "stock.cubin").read_bytes()
    _need(sha(stock) == STOCK, "stock control")
    (root / "bin").mkdir()
    with editor.specialize(root) as digest:
        header = target.parent / editor._FOLDER / "mmq.cuh"
        _need(
            sha(header.read_bytes()) == digest == HEADER
            and sha(target.read_bytes()) == UNIT,
            "active unit",
        )
        run([*flags, "--cubin", "-o", "combined.cubin"], cwd, timeout=180)
        library = root / "bin/libggml-cuda.so"
        run([*flags, "--shared", "-o", str(library)], cwd, timeout=180)
        exports = editor.verify_exports(root, True)
        run(
            [
                Path(objcopy).resolve(),
                "-O",
                "binary",
                "--only-section=.nv_fatbin",
                str(library),
                "linked.fatbin",
            ],
            cwd,
        )
        details = verify(
            stock,
            (cwd / "combined.cubin").read_bytes(),
            (cwd / "linked.fatbin").read_bytes(),
        )
    _need(
        target.read_bytes() == layout._STOCK
        and list(target.parent.iterdir()) == [target]
        and layout_lab._headers(root) == headers
        and layout_lab._headers(tree) == headers,
        "restore",
    )
    return {
        **details,
        "header": HEADER,
        "unit": UNIT,
        "editor": sha(Path(editor.__file__).read_bytes()),
        "library": sha(library.read_bytes()),
        "exports": exports,
        "nvcc": version,
        "restored": True,
        "compile_only": True,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
