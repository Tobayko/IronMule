"""Private staging and file checks for explicit, user-owned Linux builds.

A receipt detects corruption of a local build. It does not authenticate a
directory obtained from somebody else. No build is discovered automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .errors import InvalidRequest

RECEIPT = "backend.json"


def run_tool(command: list[str], work: Path, env: dict[str, str]) -> None:
    """Bound the entire compiler process group and keep account settings out."""
    env = dict(env, PATH=os.environ.get("PATH", os.defpath), HOME=str(work), TMPDIR=str(work),
               LC_ALL="C", GIT_CONFIG_NOSYSTEM="1", GIT_CEILING_DIRECTORIES=str(work))
    with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                          start_new_session=True) as process:
        try:
            status = process.wait(timeout=3600)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        if status:
            raise InvalidRequest(f"{command[0]} exited with status {status}. Check the toolchain output above.")


@contextmanager
def staging(output: Path):
    """Reserve a new destination. Publish only a complete, probed runtime."""
    if output.is_symlink() or output.exists():
        raise InvalidRequest("output already exists. Use a new directory or check the existing build.")
    output.mkdir(mode=0o700, parents=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".build-", dir=output) as temp:
            work = Path(temp).resolve()
            bundle = work / "runtime"
            bundle.mkdir(mode=0o700)
            yield work, bundle
            if not (bundle / RECEIPT).is_file():
                raise InvalidRequest("missing build receipt")
            bundle.rename(output / "runtime")
    except BaseException:
        # Never remove a user's files, even if something else wrote here while we built.
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def inventory(bundle: Path) -> dict[str, str]:
    files = {}
    for path in sorted(bundle.rglob("*")):
        name = path.relative_to(bundle).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            # Only aliases to a regular file in the same library directory.
            link = path.readlink()
            if (path.parent != bundle / "lib" or link.name != str(link) or
                    not stat.S_ISREG((path.parent / link).lstat().st_mode)):
                raise InvalidRequest("invalid library link")
            files[name] = "link:" + link.name
        elif stat.S_ISDIR(info.st_mode):
            continue
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise InvalidRequest("unexpected backend file")
        elif name != RECEIPT:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            files[name] = digest.hexdigest()
    return files


def read_receipt(directory: Path) -> dict:
    for item in (directory, directory / "runtime"):
        info = item.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise InvalidRequest("use a private build directory you own")
    path = directory / "runtime" / RECEIPT
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
        raise InvalidRequest("invalid build receipt")
    raw = path.read_bytes()
    entry = json.loads(raw)
    if not isinstance(entry, dict) or raw != json.dumps(entry, sort_keys=True).encode():
        raise InvalidRequest("invalid build receipt")
    return entry
