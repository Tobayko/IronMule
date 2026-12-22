"""Reversible private binding of the J=8 and J=16 MMQ fixed-K kernels.

The two host hooks count successful mixed and paired submissions separately,
including graph capture. They do not count graph replay or attest completion,
numerical accuracy or serving performance.
"""

from __future__ import annotations

import mmap
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from ironmule import layout_codegen as layout
from ironmule._experience_store import sha

HEADER = "98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
# Previous generated header -> exact unit digest, accepted only for rollback.
_RETIRED = {
    b"d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f":
        "e300f1dcbed355538baba21ec875d3587bd2e43d7a9d29d66cc120234525ab0d",
    b"f6fc4b34350933ddcfd05482bff8a4fbb2f06a28680060aa7220cb42d9ef3079":
        "80a2a6607b489f4dff7451e455b8b1dd09c3bb7d8d3e1665c19368d143c06c00",
    b"21f55081bda37245d923a538648a657b50a050a6b87dc2be068e19ae8f71dc11":
        "2111f795029d86325ceecaa75c394b340f2585cf5eff24c3399d8701c77470dc",
}
_FOLDER = "ironmule-profile"
_MARKER = ".ironmule-profile.binding"
_EXPORTS = ("ironmule_profile_mmq_calls", "ironmule_profile_mmq_sha256", "ironmule_profile_pair_calls")

# Each hook runs only inside its own guarded launch.
_UNIT = b"""#include <atomic>
#include <cstdint>
static std::atomic<uint64_t> im_profile_count{0};
#define IRONMULE_FIXED_SUBMITTED() im_profile_count.fetch_add(1, std::memory_order_relaxed)
static std::atomic<uint64_t> im_pair_count{0};
#define IRONMULE_FIXED_PAIR_SUBMITTED() im_pair_count.fetch_add(1, std::memory_order_relaxed)
#include "ironmule-profile/mmq.cuh"
#undef IRONMULE_FIXED_PAIR_SUBMITTED
#undef IRONMULE_FIXED_SUBMITTED
DECL_MMQ_CASE(GGML_TYPE_Q4_K);

extern "C" __attribute__((visibility("default"))) uint64_t ironmule_profile_mmq_calls() {
    return im_profile_count.load(std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default"))) uint64_t ironmule_profile_pair_calls() {
    return im_pair_count.load(std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default"))) const char *ironmule_profile_mmq_sha256() {
    return "%s";
}
""" % HEADER.encode()


def _files(headers):
    from . import profile_pair

    files = {
        k.removeprefix(layout._PREFIX): v
        for k, v in headers.items()
        if k.startswith(layout._PREFIX)
    }
    generated = profile_pair.combined(files["mmq.cuh"])
    if sha(generated) != HEADER:
        raise ValueError("unexpected generated profile header")
    files["mmq.cuh"] = generated
    return files


def _restore(target, mode, headers):
    folder, marker = target.parent / _FOLDER, target.parent / _MARKER
    layout._check(target)
    current = target.read_bytes()
    if not layout._exists(marker):
        if current != layout._STOCK or layout._exists(folder):
            raise ValueError("unrecognized profile template or folder")
        return
    layout._check(marker)
    digest = marker.read_bytes()
    unit = sha(_UNIT) if digest == HEADER.encode() else _RETIRED.get(digest)
    if unit is None or (current != layout._STOCK and sha(current) != unit):
        raise ValueError("unrecognized profile binding")
    if layout._exists(folder):
        layout._check(folder, directory=True)
        vendors = folder / "vendors"
        paths = list(folder.iterdir())
        if vendors in paths:
            layout._check(vendors, directory=True)
            paths.remove(vendors)
            paths.extend(vendors.iterdir())
        # A partial private copy is recoverable only before the switch or
        # after rollback. Never erase an unrecognized file or directory.
        expected = _files(headers)
        pending = folder / ".switch"
        backup = folder / ".rollback"
        for path in paths:
            layout._check(path)
            wanted = expected.pop(str(path.relative_to(folder)), None)
            if path == folder / "mmq.cuh":
                if sha(path.read_bytes()).encode() != digest:
                    raise ValueError("unrecognized private profile header")
                continue
            if path == pending:
                if sha(path.read_bytes()) != unit:
                    raise ValueError("unrecognized pending profile unit")
                continue
            if path == backup:
                wanted = layout._STOCK
            if path.read_bytes() != wanted:
                raise ValueError("unrecognized private profile file")
        if current != layout._STOCK:
            if (
                expected
                or backup not in paths
                or pending in paths
                or layout._check(backup) != mode
            ):
                raise ValueError("incomplete active profile binding")
            layout._rollback(target, backup)
            paths.remove(backup)
        for path in paths:
            path.unlink()
        if vendors.exists():
            vendors.rmdir()
        folder.rmdir()
    elif current != layout._STOCK:
        raise ValueError("missing private profile headers")
    marker.unlink()


def recover(tree):
    """Leave absent trees and independently managed layout bindings to their owner."""
    parent = (Path(tree) / layout.TARGET).parent
    if not any(layout._exists(parent / name) for name in (_FOLDER, _MARKER)):
        return
    with layout._locked(tree) as args:
        _restore(*args)


@contextmanager
def specialize(tree):
    """Bind the pinned unit for exactly the lifetime of a private native build."""
    with layout._locked(tree) as (target, mode, headers):
        if any(
            layout._exists(target.parent / name)
            for name in (layout._MARKER, layout._FOLDER)
        ):
            raise ValueError("conflicting Q4_K layout")
        _restore(target, mode, headers)
        files = _files(headers)
        folder = target.parent / _FOLDER
        layout._copy(target.parent / _MARKER, HEADER.encode())
        try:
            folder.mkdir(mode=0o700)
            (folder / "vendors").mkdir(mode=0o700)
            for name, body in files.items():
                layout._copy(folder / name, body)
            pending, backup = folder / ".switch", folder / ".rollback"
            layout._copy(backup, layout._STOCK, mode)
            layout._copy(pending, _UNIT, mode)
            os.replace(pending, target)
            try:
                yield HEADER
            finally:
                layout._check(target)
                if target.read_bytes() != _UNIT:
                    raise ValueError("profile template changed during compilation")
                layout._rollback(target, backup)
        finally:
            _restore(target, mode, headers)


def verify_exports(build, enabled: bool):
    """Reject missing, stale or incompatible profile symbols without loading code."""
    from .generation_build import _source_library

    if type(enabled) is not bool:
        raise ValueError("invalid MMQ profile selection")
    library = _source_library(Path(build) / "bin", "libggml-cuda.so")
    listing = subprocess.check_output(
        ["readelf", "--dyn-syms", "--wide", "--", str(library)],
        text=True,
        timeout=15,
        env={"PATH": os.defpath, "LC_ALL": "C"},
    )
    found = []
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 8:
            continue
        name = fields[7].split("@")[0]
        if enabled and name in (
            "ironmule_layout_calls",
            "ironmule_layout_sha256",
            "ironmule_short_mmq_calls",
        ):
            raise ValueError("conflicting profile and layout exports")
        if name.startswith(("ironmule_profile_mmq_", "ironmule_profile_pair_")):
            if fields[3:6] != ["FUNC", "GLOBAL", "DEFAULT"] or not fields[6].isdigit():
                raise ValueError("invalid MMQ profile export")
            found.append(fields[7])
    if sorted(found) != (list(_EXPORTS) if enabled else []):
        raise ValueError("wrong MMQ profile exports")
    with (
        library.open("rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if (data.find(HEADER.encode() + b"\0") >= 0) != enabled or any(
            data.find(old + b"\0") >= 0 for old in _RETIRED
        ):
            raise ValueError("wrong linked MMQ profile marker")
    return sorted(found)
