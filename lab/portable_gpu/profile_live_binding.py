"""Reversible, compile-only SM86 binding for live J8 and the isolated J16.

Keep the prefix build intact. Write the new editor next to the five original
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
    profile_live_build,
    profile_mmq,
    profile_pair,
    profile_pair_panel,
    profile_trial,
    profile_y_copy,
    profile_y_panel,
)
from . import profile_live_panel as panel
from . import profile_live_routes as routes
from . import profile_live_y as live
from . import profile_y_binding as legacy
from .profile_live_review import PIN

HEADER = "166dd96da88fb6f96211ea521f80f00c1a9a0c38d320f473b641ad3c1b9e23ca"
UNIT = "6c8ba4a2534b3a1f598cec9caaeaeef0d87702d28dc674cd91eb251a3a9a3daa"
PREVIOUS = "c2e227554cb8ab847e68b90e53e9878857244153cafa8904a974bd7826acd747"
STOCK = legacy.STOCK
J8 = "2c6cab4cc1f5ff8438d6cf9b4a7c0dade16ada6609fe4126fa7d7e748bff978b"
J8_HEADER = "4fdc894a05c5e0a0deff47acac5217c6d62cdd25e1cd99555ffac4128c3cdf4a"
NATIVE = "c5a0f0994d6459fcf389b93ed5f9f221aebf21c0f3649013317ab858793f0d78"
LIBRARY = "800eb5abd2771686eeff9d887f5c47c9b8395aa56d16add6c1b26e7581ceb485"
EDITOR = "profile_live_native.py"


def _need(condition, reason):
    if not condition:
        raise ValueError(f"unverified live service unit ({reason})")


def combined(stock):
    """Keep distinct kernels. Only the J8 wrapper may use the live helper."""
    profile_trial.prefix_sources()
    j8 = routes.specialize(
        live.specialize(profile_y_copy.specialize(profile_fixed.generate(stock)))
    )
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
    dispatch = routes.dispatch().encode()
    _need(j8.count(dispatch) == j8.count(declaration) == 1, "J8 dispatch")
    source = j8.replace(declaration, kernel + declaration).replace(
        dispatch, dispatch + guard
    )
    _need(
        sha(source) == HEADER
        and source.replace(kernel, b"", 1).replace(guard, b"", 1) == j8
        and source.count(b"im_live_mmq<8>") == source.count(b"im_fixed_mmq<16>") == 1
        and source.count(b"IRONMULE_FIXED_SUBMITTED();") == 1
        and source.count(b"IRONMULE_FIXED_PAIR_SUBMITTED();") == 1,
        "combined header",
    )
    return source


def sources():
    """Add one editor without mutating the five older modules or their identities."""
    overlay = legacy.sources()
    previous = overlay[legacy.EDITOR]
    _need(sha(previous) == PREVIOUS, "previous editor")
    text = previous.decode()
    once = profile_mmq._once
    text = once(text, "bounded J8 and fixed J16", "live J8 and fixed J16")
    text = once(text, legacy.HEADER, HEADER)
    text = once(
        text,
        "_RETIRED = {",
        '_RETIRED = {\n    b"' + legacy.HEADER + '":\n        "' + legacy.UNIT + '",',
    )
    _need(text.count("profile_y_binding") == 2, "editor imports")
    text = text.replace("profile_y_binding", "profile_live_binding")
    text = once(
        text,
        '"ironmule_profile_mmq_calls",',
        '"ironmule_profile_mmq_calls", "ironmule_profile_mmq_panel", "ironmule_profile_mmq_rows",',
    )
    text = once(text, "im_profile_count{0};", "im_live_counts[111]{};")
    text = once(
        text,
        "im_profile_count.fetch_add",
        "im_live_counts[args.ncols_dst / 8].fetch_add",
    )
    # Only the guarded path can index the counters. Count graph submission
    # (including capture), never infer completion or replay from this signal.
    valid = " || ".join(f"n == {n}" for n in panel.ROWS)
    text = once(
        text,
        "return im_profile_count.load(std::memory_order_relaxed);",
        """uint64_t total = 0;
    for (const auto & count : im_live_counts) total += count.load(std::memory_order_relaxed);
    return total;
}
extern "C" __attribute__((visibility("default"))) uint64_t ironmule_profile_mmq_rows(int n) {
    if (@ROWS@) return im_live_counts[n].load(std::memory_order_relaxed);
    return UINT64_MAX;
}
extern "C" __attribute__((visibility("default"))) const char *ironmule_profile_mmq_panel() {
    return "@PANEL@";""".replace("@ROWS@", valid).replace("@PANEL@", PIN),
    )
    marker = "if (data.find(HEADER.encode()"
    text = once(
        text,
        marker,
        f'if (data.find(b"{PIN}\\0") >= 0) != enabled:\n'
        '            raise ValueError("wrong linked panel marker")\n'
        f"        {marker}",
    )
    return {**overlay, EDITOR: text.encode()}


def checked(editor):
    """Check all six imported files, both units and the exact recovery chain."""
    from . import profile_y_native as previous

    legacy.checked(previous)
    path = Path(editor.__file__)
    _need(
        path.name == EDITOR
        and not path.is_symlink()
        and path.resolve().parent == Path(previous.__file__).resolve().parent
        and path.read_bytes() == sources()[EDITOR]
        and editor.HEADER == HEADER
        and sha(editor._UNIT) == UNIT
        and editor._RETIRED
        == {**previous._RETIRED, legacy.HEADER.encode(): legacy.UNIT}
        and HEADER.encode() not in editor._RETIRED,
        "binding editor",
    )
    return editor


def check_worker(root):
    """Check the whole pinned isolated build. This accepts no benchmark result."""
    profile_trial.prefix_sources()
    root = Path(root)
    _need(root.resolve() == root.absolute(), "worker directory")
    spec = panel._spec(root)
    panel.frames.checked(Path(profile_live_build.__file__), panel.GENERATOR)
    _need(
        panel.frames.checked(root / "panel.json", PIN) == panel._manifest(root, spec)
        and all(
            sha(profile_live_build.program(arm)) == spec["arms"][arm]["worker"]
            for arm in panel.ARMS
        )
        and spec["arms"][panel.MODE]["header"] == J8_HEADER
        and spec["arms"][panel.MODE]["device_code"] == J8,
        "isolated worker",
    )
    return PIN


def verify(stock, native, fatbin):
    """Compare native code extracted from the linked single-unit shared object."""
    _need(sha(stock) == STOCK, "stock control")
    image = profile_y_copy._embedded(fatbin, native)
    controls = profile_mmq._code(stock, 8)
    candidate = profile_mmq._code(native, 8)
    additions = {
        live.SYMBOL: J8,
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
        "j8": additions[live.SYMBOL],
        "j16": additions[profile_pair.SYMBOL],
        "unchanged": len(controls),
    }


def build(editor, tree, worker, destination):
    """Compile and link one instrumented Q4_K unit in a fresh disposable tree."""
    checked(editor)
    check_worker(worker)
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
        run([Path(objcopy).resolve(), "--strip-all", str(library)], cwd)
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
    _need(sha(library.read_bytes()) == LIBRARY, "linked host")
    return {
        "panel": check_worker(worker),
        "build": panel.BUILD,
        "rows": panel.ROWS,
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


def snapshot(image, *, candidate):
    """Sample an already pinned, mapped image at a synchronized probe boundary."""
    import ctypes

    _need(type(candidate) is bool and image is not None, "image selection")
    api = {
        "ironmule_profile_mmq_sha256": ([], ctypes.c_char_p),
        "ironmule_profile_mmq_panel": ([], ctypes.c_char_p),
        "ironmule_profile_mmq_calls": ([], ctypes.c_uint64),
        "ironmule_profile_mmq_rows": ([ctypes.c_int], ctypes.c_uint64),
        "ironmule_profile_pair_calls": ([], ctypes.c_uint64),
    }
    for name, (args, result) in api.items():
        fn = getattr(image, name, None)
        _need((fn is not None) == candidate, "profile API")
        if candidate:
            fn.argtypes, fn.restype = args, result
    if not candidate:
        return None
    _need(
        image.ironmule_profile_mmq_sha256() == HEADER.encode()
        and image.ironmule_profile_mmq_panel() == PIN.encode(),
        "loaded profile",
    )
    total = image.ironmule_profile_mmq_calls()
    paired = image.ironmule_profile_pair_calls()
    counts = [image.ironmule_profile_mmq_rows(n) for n in panel.ROWS]
    _need(
        image.ironmule_profile_mmq_calls() == total
        and image.ironmule_profile_pair_calls() == paired,
        "concurrent submission",
    )
    sample = {
        "header": HEADER,
        "panel": PIN,
        "j8": total,
        "j16": paired,
        "rows": dict(zip(map(str, panel.ROWS), counts, strict=True)),
    }
    _validate(sample)
    return sample


def _validate(sample):
    _need(
        type(sample) is dict
        and set(sample) == {"header", "panel", "rows", "j8", "j16"}
        and sample["header"] == HEADER
        and sample["panel"] == PIN
        and type(sample["rows"]) is dict
        and set(sample["rows"]) == set(map(str, panel.ROWS))
        and all(
            type(n) is int and 0 <= n < 2**63
            for n in (sample["j8"], sample["j16"], *sample["rows"].values())
        )
        and sum(sample["rows"].values()) == sample["j8"],
        "submission snapshot",
    )


def check_prefix(before, first, last):
    """Check one cold (26,55) wave, sampling after each of its two native calls.

    Equal totals from two serial prefill calls or a replay with no new
    submissions are insufficient. This check grants no service authority.
    """
    for sample in (before, first, last):
        _validate(sample)
    for start, end, size in ((before, first, 52), (first, last, 29)):
        _need(
            end["j16"] == start["j16"]
            and end["j8"] - start["j8"] == 39
            and all(
                end["rows"][n] - count == (39 if n == str(size) else 0)
                for n, count in start["rows"].items()
            ),
            "unexpected prefix submissions",
        )
    return {"j8": 78, "j16": 0, "rows": [52, 29], **panel.DENY}
