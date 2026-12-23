"""Rebuild and check a private CPU/GPU study payload locally. No provider or launch API."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from pathlib import Path

from . import profile_overlap

BASE = "e02b80bbaa70812e63210107274d928bcd5e0a5a959997575594e8ccf38a74f9"
SOURCES = "51dc817878b3cc18abeca2829b86ddabaa88fa737225c8335545a1752efff512"
INVENTORY = "055b8e41c14c0474f0d2d35bd9e91a468209cc0da9af3d92fca311ca1cc9f364"
PROBE = "46ff5eb3eb600791327652f6fc420824da665fbe9a65f91f83e4dfbde8c42c97"
ROOT = Path(__file__).resolve().parents[2]
LAB = "im/lab/portable_gpu/"
EXTRA = (
    "profile_front.py",
    "profile_scalar.py",
    "results/rtx-a6000-short-waves-20261222.json",
    "results/rtx-a6000-before-waves-20261222.json",
)
PLANNER = (
    "im/native/experiment_planner/target/release/libironmule_experiment_planner.so"
)
EXECUTABLE = frozenset(
    ("screening/stock", "screening/fixed-k", "pair/stock", "pair/fixed-pair")
)
LIMIT = 4_000_000


def _need(condition, reason):
    if not condition:
        raise ValueError(f"unverified mixed worker ({reason})")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path, limit=LIMIT):
    path = Path(path)
    _need(
        not path.is_symlink()
        and path.is_file()
        and path.resolve(strict=True) == path.absolute(),
        "indirect input",
    )
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        _need(
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit,
            "unsafe file",
        )
        data = stream.read(limit + 1)
        _need(len(data) == info.st_size, "file changed")
        return data


def _manifest(files):
    return b"".join(f"{_sha(files[n])}  {n}\n".encode() for n in sorted(files))


def _previous(path):
    # Inspect only the exact old private bundle. No tar member is extracted.
    raw = _read(path)
    _need(_sha(raw) == BASE, "base digest")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        _need(
            len(members) == len(set(archive.getnames())) == 297
            and all(
                m.isfile()
                and m.name == Path(m.name).as_posix()
                and not m.name.startswith("/")
                and ".." not in Path(m.name).parts
                and m.mode == _mode(m.name)
                and 0 <= m.size <= 2_000_000
                for m in members
            ),
            "base members",
        )
        files = {m.name: archive.extractfile(m).read() for m in members}
    inventory = files.pop("inventory.txt")
    _need(
        sorted(inventory.splitlines()) == sorted(_manifest(files).splitlines()),
        "base inventory",
    )
    return files


def _mode(name):
    return 0o700 if name in EXECUTABLE else 0o600


def _inputs(previous, overlay):
    templates = profile_overlap.panel_sources(with_binding=True)
    files = dict(previous)
    for name in (*previous, *(LAB + k for k in EXTRA)):
        if not name.startswith("im/"):
            continue
        if name == PLANNER:
            # The Rust shared object is a pinned private build, outside the source zip.
            continue
        key = name.removeprefix(LAB)
        if key in templates:
            data = templates[key]
            _need(data == previous[name], "overlay differs from qualified build")
            if overlay is not None:
                _need(
                    _read(Path(overlay) / name[3:]) == data, "private overlay mismatch"
                )
        else:
            data = _read(ROOT / name[3:])
        files[name] = data
    return files


def _script(script, *, setup):
    # All learn/status/audit calls inherit this binding, including the initial G1.
    anchor = b"export IRONMULE_PROFILE_PREFIX=paired-prefix-v1\n"
    _need(
        script.count(anchor) == 1 and b"IRONMULE_PROFILE_FRONT" not in script,
        "ambiguous profile activation",
    )
    script = script.replace(
        anchor, anchor + b"export IRONMULE_PROFILE_FRONT=mixed-rows-v1\n"
    )
    if setup:
        anchor = b"print('oracle complete')"
        _need(script.count(anchor) == 1, "missing preflight")
        script = script.replace(
            anchor,
            b"""from lab.portable_gpu import profile_front, profile_scalar
from ironmule import ttft_policy
if os.environ["IRONMULE_PROFILE_FRONT"] != ttft_policy.MIXED_DECODE or not profile_front.nomination():
    raise RuntimeError("unbound mixed decode search")
print('oracle complete')""",
        )
    else:
        _need(script.count(b"cd /work/im\n") == 1, "missing stage root")
        script = script.replace(
            b"cd /work/im\n",
            b"cd /work/im\n(cd /work && sha256sum --quiet -c inventory.txt)\n",
        )
    return script


def assemble(base, *, overlay=None):
    files = _inputs(_previous(base), overlay)
    _need(
        _sha(_manifest({k: v for k, v in files.items() if k.startswith("im/")}))
        == SOURCES,
        "runtime sources",
    )
    for name in ("setup.sh", "stage.sh"):
        files[name] = _script(files[name], setup=name == "setup.sh")
    files["inventory.txt"] = _manifest(files)
    return files


def _pack(files):
    container = io.BytesIO()
    with tarfile.open(fileobj=container, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = _mode(name)
            tar.addfile(item, io.BytesIO(data))
    compressed = gzip.compress(container.getvalue(), compresslevel=9, mtime=0)
    _need(len(compressed) < LIMIT, "transfer budget")
    return compressed


def _verify_files(root, files):
    paths = set()
    for path in root.rglob("*"):
        _need(not path.is_symlink(), "indirect member")
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        _need(
            name in files
            and stat.S_IMODE(path.stat().st_mode) == _mode(name)
            and _read(path) == files[name],
            "installed member",
        )
        paths.add(name)
    _need(paths == files.keys(), "missing member")


def _release(files):
    inventory = files.get("inventory.txt")
    _need(
        type(inventory) is bytes
        and _sha(inventory) == INVENTORY
        and inventory
        == _manifest({k: v for k, v in files.items() if k != "inventory.txt"}),
        "release inventory",
    )


def _stage(raw, root, files):
    _release(files)
    _need(_pack(files) == raw, "noncanonical transfer")
    root.mkdir(mode=0o700)
    # Decode the checked transfer again. Never follow tar links or extractall().
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        _need(archive.getnames() == sorted(files), "transfer inventory")
        for item in archive:
            _need(
                item.isfile()
                and item.mode == _mode(item.name)
                and item.size == len(files[item.name]),
                "transfer metadata",
            )
            dest = root / item.name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                os.fchmod(stream.fileno(), item.mode)
                stream.write(archive.extractfile(item).read())
    _verify_files(root, files)


def _probe(root, files, history=(), veto=()):
    _release(files)
    _verify_files(root, files)
    _need(
        len(history) in (0, 3) and (not veto or len(veto) == 4 and history),
        "archive selection",
    )
    child = _read(Path(__file__).with_name("profile_worker_probe.py"))
    _need(_sha(child) == PROBE, "probe digest")
    env = {
        "PATH": os.defpath,
        "HOME": str(root.parent),
        "CUDA_VISIBLE_DEVICES": "-1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "LC_ALL": "C",
    }
    cmd = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        child.decode(),
        sysconfig.get_path("purelib"),
        *[str(p.resolve(strict=True)) for p in (*history, *veto)],
    ]
    result = subprocess.run(
        cmd, cwd=root, env=env, stdout=subprocess.PIPE, timeout=150, check=False
    )
    _need(result.returncode == 0, "isolated check")
    report = json.loads(result.stdout)
    _release(files)
    _verify_files(root, files)
    _need(
        report["launch_authorized"]
        is report["serving_authorized"]
        is report["g2"]
        is False
        and report["device_measurements"] == 0,
        "unexpected authority",
    )
    return report


def check(raw, files, *, history=(), veto=()):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "stage"
        _stage(raw, root, files)
        for name in ("screen.sh", "pair.sh", "setup.sh", "stage.sh"):
            subprocess.run(
                ["bash", "-n", name],
                env={"PATH": os.defpath},
                cwd=root,
                check=True,
                timeout=5,
            )
        report = _probe(root, files, history, veto)
    return dict(
        report,
        source_sha256=SOURCES,
        archive_sha256=_sha(raw),
        bytes=len(raw),
        inventory_sha256=_sha(files["inventory.txt"]),
        members=len(files),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument(
        "--history", type=Path, nargs=3, metavar=("SHORT", "WAKE", "BEFORE")
    )
    parser.add_argument(
        "--controls",
        dest="veto",
        type=Path,
        nargs=4,
        metavar=("J8_ARCHIVE", "J8_HOST", "J16_ARCHIVE", "J16_HOST"),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    files = assemble(args.base, overlay=args.overlay)
    raw = _read(args.check) if args.check else _pack(files)
    report = check(raw, files, history=args.history or (), veto=args.veto or ())
    if args.build:
        with args.build.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        _need(_read(args.build) == raw, "write verification")
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
