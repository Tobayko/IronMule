"""Offline cross-version recovery and native code identity for the bounded J8 unit."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import test_layout_codegen as fixtures

from ironmule import layout_codegen as layout
from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab, profile_overlap
from lab.portable_gpu import profile_y_binding as b

original, tree = fixtures.original, fixtures.tree


def test_new_editor_does_not_replace_prefix_build():
    overlay = b.sources()
    editor = overlay.pop(b.EDITOR)
    assert overlay == profile_overlap.panel_sources(with_binding=True)
    assert (
        sha(editor)
        == "c2e227554cb8ab847e68b90e53e9878857244153cafa8904a974bd7826acd747"
    )
    assert b.HEADER.encode() not in overlay["profile_binding.py"]
    assert editor.count(b.HEADER.encode()) == editor.count(b.OLD_UNIT.encode()) == 1
    assert b"from . import profile_y_binding" in editor


def test_original_ten_size_dispatch_is_ineligible(original):
    with pytest.raises(ValueError, match="prefix build"):
        b.combined(original[0][layout_lab.TARGET])


_SCRIPT = """
import os, sys
from pathlib import Path
from ironmule import layout_codegen as layout
from ironmule._experience_store import sha
from lab.portable_gpu import profile_y_binding as b, profile_y_native as editor
from lab.portable_gpu import profile_binding as prefix
if not __debug__:
    raise RuntimeError("Enable assertions")
tree = Path(sys.argv[1])
unit = tree / layout.TARGET
mode = sys.argv[2]
assert editor is b.checked(editor)
assert sha(prefix._UNIT) == b.OLD_UNIT and editor._RETIRED[prefix.HEADER.encode()] == b.OLD_UNIT
if mode in ("previous","bounded"):
    binding = prefix if mode == "previous" else editor
    with binding.specialize(tree) as digest:
        header = (unit.parent / binding._FOLDER / "mmq.cuh").read_bytes()
        assert sha(header) == digest == binding.HEADER
        assert header.count(b"args.ncols_dst == 232") == 1
        assert header.count(b"im_fixed_mmq<16><<<") == 1
        assert header.count(b"im_bounded_mmq<8><<<") == int(mode == "bounded")
        assert header.count(b"im_fixed_mmq<8><<<") == int(mode == "previous")
        assert unit.read_bytes() == binding._UNIT
        try:
            prefix.recover(tree)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("concurrent recovery")
        os._exit(29)
elif mode == "exception":
    try:
        with editor.specialize(tree):
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
else:
    editor.recover(tree)
    editor.recover(tree)
assert unit.read_bytes() == layout._STOCK and list(unit.parent.iterdir()) == [unit]
"""


@pytest.fixture()
def interrupted(tree):
    root = tree / "overlay"
    folder = root / "lab/portable_gpu"
    folder.mkdir(parents=True)
    for name, src in b.sources().items():
        (folder / name).write_bytes(src)

    def run(mode, expected=0, reason=""):
        env = {
            "PATH": os.defpath,
            "PYTHONPATH": os.pathsep.join(
                [str(root), str(Path(b.__file__).resolve().parents[2])]
            ),
            "CUDA_VISIBLE_DEVICES": "-1",
        }
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _SCRIPT, str(tree), mode],
            env=env,
            cwd=root,
            check=False,
            timeout=30,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == expected and reason in proc.stderr, proc.stderr

    return run


@pytest.mark.parametrize("mode", ["previous", "bounded", "exception"])
def test_worker_death_keeps_original_and_recovers_exactly(
    interrupted, tree, original, mode
):
    unit = tree / layout.TARGET
    interrupted(mode, 0 if mode == "exception" else 29)
    if mode != "exception":
        assert sha(unit.read_bytes()) == (b.OLD_UNIT if mode == "previous" else b.UNIT)
    interrupted("restart")
    assert unit.read_bytes() == original[1]
    assert unit.stat().st_mode & 0o777 == 0o644
    assert layout_lab._headers(tree) == original[0]


@pytest.mark.parametrize("damage", ["marker", "unit", "header", "rollback", "editor"])
def test_changed_recovery_inputs_preserved_until_restored(interrupted, tree, damage):
    interrupted("bounded", 29)
    unit = tree / layout.TARGET
    folder = unit.parent / "ironmule-profile"
    path = {
        "marker": unit.parent / ".ironmule-profile.binding",
        "unit": unit,
        "header": folder / "mmq.cuh",
        "rollback": folder / ".rollback",
        "editor": tree / "overlay/lab/portable_gpu" / b.EDITOR,
    }[damage]
    before = path.read_bytes()
    path.write_bytes(before + b"\n")
    interrupted("restart", 1, "ValueError")
    assert path.read_bytes() == before + b"\n"
    assert sha(unit.read_bytes()) == b.UNIT or damage == "unit"
    path.write_bytes(before)
    interrupted("restart")
    assert unit.read_bytes() == layout._STOCK


@pytest.fixture(scope="module")
def images():
    location = os.environ.get("IRONMULE_TEST_BOUNDED_UNIT")
    if not location:
        pytest.skip("isolated SM86 service unit required")
    root = Path(location) / "ggml"
    return tuple(
        (root / name).read_bytes()
        for name in ("stock.cubin", "combined.cubin", "linked.fatbin")
    )


def test_linked_device_sections_match_the_two_isolated_symbols(images):
    report = b.verify(*images)
    assert report["unchanged"] == 128
    assert report["embedded"] == sha(images[1])
    assert (
        report["j8"] == b.J8
        and report["j16"]
        == "a0d99457e8d7c0e72e21b3d06731099b89e3fdc395fac1ece752e9f8045d70d3"
    )


@pytest.mark.parametrize(
    "damage", ["stock", "mixed", "pair", "foreign", "truncate", "duplicate"]
)
def test_corrupt_native_code_is_never_accepted(images, damage):
    stock, native, fatbin = images
    if damage == "stock":
        stock = native
    elif damage == "foreign":
        native = stock
    elif damage == "truncate":
        fatbin = fatbin[:-1]
    elif damage == "duplicate":
        fatbin += native
    else:
        import struct

        symbol = (
            b.profile_y_copy if damage == "mixed" else b.profile_pair
        ).SYMBOL.encode()
        (table,) = struct.unpack_from("<Q", native, 40)
        size, count, strings = struct.unpack_from("<HHH", native, 58)
        (names,) = struct.unpack_from("<Q", native, table + strings * size + 24)
        entries = [table + i * size for i in range(count)]
        (position,) = [
            p
            for p in entries
            if native.startswith(
                symbol + b"\x00", names + struct.unpack_from("<I", native, p)[0]
            )
        ]
        (offset,) = struct.unpack_from("<Q", native, position + 24)
        changed = native[:offset] + bytes([native[offset] ^ 1]) + native[offset + 1 :]
        fatbin = fatbin.replace(native, changed, 1)
        native = changed
    with pytest.raises(ValueError):
        b.verify(stock, native, fatbin)
