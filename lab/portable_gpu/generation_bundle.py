"""Transport a complete CUDA study as data. Supply the digest from a trusted channel."""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import tempfile
import zlib
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from ironmule._experience_store import sha

from . import (
    champion_store,
    generation_history,
    layout_check,
    paired_watch,
    verify_generations,
)

# A single layout experiment adds two 14,647,296-byte arrays to the final export.
_MAX_FILE = 8 << 20
_MAX_JOURNAL = 128 << 20
_MAX_TOTAL = 192 << 20
_TRIAL = re.compile("[1-9][0-9]{0,19}")
_REQUIRED = {"before.json", "after.json", "model.json", "scope.json", "verification.json", "calibration.json",
             "archive.json", "verdict.json", "generated.cu",
             *(f"{i}-{arm}.json" for i, order in enumerate(paired_watch.ORDERS) for arm in order)}
_STRATEGY = {"screen.json", "confirmation.json"}
_LAYOUT = {"layout.cuh", "layout-test.json"}
_ALLOWED = _REQUIRED | _STRATEGY | _LAYOUT | {"canary.json", "experience.zip"}


@contextmanager
def _source(path, limit):
    if Path(os.path.abspath(path)) != path.resolve(strict=True):
        raise ValueError("symlink in evidence path")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= limit:
            raise ValueError("unsafe or oversized evidence file")
        yield stream, info.st_size


def _read(path, limit=_MAX_FILE, *, sync=False):
    with _source(path, limit) as (stream, size):
        data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError("evidence changed during read")
        if sync:
            os.fsync(stream.fileno())
        return data


def _json(path):
    return json.loads(_read(path), object_pairs_hook=paired_watch._unique_pairs)


def _files(scope, passed):
    files = _REQUIRED.copy()
    if "strategy" in scope:
        files.update(_STRATEGY)
        if "layout" in scope["strategy"]:
            files.update(_LAYOUT)
    if passed:
        files.add("canary.json")
    return files


def _folders(root):
    if any(root.glob("pending-*")):
        raise ValueError("unresolved pending trial")
    folders = sorted((p for p in root.iterdir() if p.name.isdigit()), key=lambda p: (len(p.name), p.name))
    if not folders or any(not _TRIAL.fullmatch(p.name) or p.is_symlink() or not p.is_dir() for p in folders):
        raise ValueError("expected numeric trial directories")
    return folders


def _inventory(root):
    folders = _folders(root)
    names = {"status.json", f"{folders[-1].name}/experience.zip"}
    for folder in folders:
        files = _files(_json(folder / "scope.json"), _json(folder / "verdict.json")["passed"] is True)
        names.update(f"{folder.name}/{file}" for file in files)
    return folders, names


def _check_journal(folders):
    # A portable journal can also hold unrelated studies or imported data.
    # Refuse to transfer those even if the trial replay itself would succeed.
    with ZipFile(folders[-1] / "experience.zip") as archive:
        if archive.comment or any(i.compress_type != ZIP_STORED or i.file_size != i.compress_size
                                  or i.flag_bits or i.comment or i.extra or i.orig_filename != i.filename
                                  or stat.S_IFMT(i.external_attr >> 16) not in (0, stat.S_IFREG)
                                  for i in archive.infolist()):
            raise ValueError("unexpected nested archive metadata")
        manifest = json.loads(archive.read("manifest.json"))
    if manifest["backup"] is not False:
        raise ValueError("refusing to transport a backup")
    rows = {row["id"]: row for row in manifest["entries"]}
    expected = {}
    for folder in folders:
        decision = _json(folder / "after.json")["event"]
        proposal = rows[decision]["payload"]["proposal"]
        calibration = _json(folder / "model.json")["calibration"]
        expected[calibration] = generation_history.CALIBRATION, set()
        expected[proposal] = generation_history.PROPOSAL, set()
        files = {"reduction.cu", "trial.json"}
        if (folder / "layout-test.json").exists():
            key = _json(folder / "layout-test.json")["event"]
            expected[key] = layout_check.KIND, {"host.f32", "device.f32"}
            files.add("layout.cuh")
        expected[decision] = champion_store.DECISION, files
    if rows.keys() != expected.keys() or any(
            row["imported"] or (row["kind"], set(row["artifacts"])) != expected[key] for key, row in rows.items()):
        raise ValueError("unrelated journal records or artifacts")


def _limit(name):
    if name == "status.json":
        return _MAX_FILE
    trial, _, file = name.partition("/")
    if not _TRIAL.fullmatch(trial) or file not in _ALLOWED:
        raise ValueError("unexpected evidence path")
    return _MAX_JOURNAL if file == "experience.zip" else _MAX_FILE


def _stage(raw, root):
    root.mkdir(mode=0o700)
    try:
        with ZipFile(BytesIO(raw)) as archive:
            names = set(archive.namelist())
            if archive.comment or len(names) != len(archive.infolist()):
                raise ValueError("duplicate members or archive comment")
            remaining = _MAX_TOTAL
            for info in archive.infolist():
                name = info.filename
                if (info.orig_filename != name or info.flag_bits or info.extra or info.comment
                        or info.external_attr >> 16 != (stat.S_IFREG | 0o600) or info.compress_type != ZIP_DEFLATED
                        or not 0 < info.file_size <= min(remaining, _limit(name))):
                    raise ValueError("unsafe or oversized evidence member")
                remaining -= info.file_size
                path = root / name
                path.parent.mkdir(mode=0o700, exist_ok=True)
                data = archive.read(info)
                if len(data) != info.file_size:
                    raise ValueError("truncated evidence")
                if name.endswith(".json"):
                    json.loads(data, object_pairs_hook=paired_watch._unique_pairs)
                with path.open("xb") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(data)
        folders, required = _inventory(root)
        if names != required:
            raise ValueError("incomplete or unexpected trial inventory")
        _check_journal(folders)
        return verify_generations.verify(root)
    except (BadZipFile, zlib.error, KeyError, TypeError, FileNotFoundError, RecursionError) as exc:
        raise ValueError("invalid generation bundle") from exc


def pack(root: Path, destination: Path) -> str:
    """Publish only the files consumed by replay. Never copy private state or logs."""
    _, names = _inventory(root)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        artifact = Path(work) / "study.zip"
        remaining = _MAX_TOTAL
        with ZipFile(artifact, "x") as archive:
            artifact.chmod(0o600)
            for name in sorted(names):
                data = _read(root / name, min(remaining, _limit(name)))
                remaining -= len(data)
                member = ZipInfo(name)
                member.external_attr = (stat.S_IFREG | 0o600) << 16
                archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=1)
        raw = _read(artifact, _MAX_TOTAL + (1 << 20))
        _stage(raw, Path(work) / "verified")
        os.link(artifact, destination)
        return sha(raw)


def unpack(source: Path, destination: Path, digest: str) -> dict:
    """Check the exact transferred bytes before parsing. Publish only a successful replay."""
    raw = _read(source, _MAX_TOTAL + (1 << 20))
    if sha(raw) != digest:
        raise ValueError("bundle SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        tree = Path(work) / "verified"
        report = _stage(raw, tree)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        tree.rename(destination)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("pack", "unpack"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("destination", type=Path)
        if name == "unpack":
            command.add_argument("sha256")
    args = parser.parse_args()
    if args.action == "pack":
        print(pack(args.source, args.destination))
    else:
        print(json.dumps(unpack(args.source, args.destination, args.sha256), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
