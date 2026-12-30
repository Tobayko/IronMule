"""Recheck a read-only research tip against its original approved source.

The current journal and recovery keys never enter the verifier. Only the
four linked public receipts and the hash-checked observation bytes needed
to prove that tip enter a clean, offline process. Source pins are reviewed
here, never supplied by a study record or inferred from the archive itself.
"""

import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from ironmule import _experience_store as store
from ironmule.experience_recovery import recover_interrupted

from . import dream_group_record as paired
from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from . import dream_recall as replay
from .dream_match import need

encode = store.encode
sha = store.sha

# A release digest covers the complete ZIP, including paths and modes.
# Installation and the study ledger are independent trust anchors.
_ARCHIVES = {
    "colpair386": (
        "d4609c999f6869365f4aa86844b939054607d93f39ecdf29f5f12fb97c12d301",
        "dream_colpair386_memory",
        "a0d93fd99efaa79580db4cb5b8fbd3077d94ceaa4c772163afd437a0554d3d62",
    )
}

_VERIFY = r"""
import importlib, json, os, sys
from pathlib import Path
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_recall
assert __debug__ and sys.flags.no_user_site and sys.flags.dont_write_bytecode
assert os.getpid()==1 and os.getcwd()=="/tmp" and not Path("/workspace").exists()
assert not any("SECRET" in k or "KEY" in k or "TOKEN" in k for k in os.environ)
study=importlib.import_module("lab.portable_gpu."+sys.argv[1])
assert Path(study.__file__)==Path("/src/lab/portable_gpu")/(sys.argv[1]+".py")
root=Path("/receipts")
rows=json.loads((root/"linked.json").read_bytes())
assert len(rows)==4
class Evidence:
    def read_artifacts(self, row, names):
        chosen=[i for i in (0,2) if rows[i]["id"]==row]
        assert len(chosen)==1
        pins=rows[chosen[0]]["artifacts"]
        assert set(names)==set(study.INPUTS if chosen[0]==0 else study.PINS|study.INPUTS)
        result={n:(root/pins[n]).read_bytes() for n in names}
        assert all(sha(data)==pins[n] for n,data in result.items())
        return result
raw,answer=dream_recall._prove(Evidence(),study,rows,sys.argv[2])
print(encode({"name":study.NAME,"inputs":len(raw),"lesson":sha(encode(answer)),"read_only":True}).decode())
"""


NS = ("cgroup", "ipc", "mnt", "net", "pid", "uts")


def validate(status, code, orphans):
    need(
        type(status) is bytes
        and 0 < len(status) <= 4096
        and status.count(b"\n") == 2
        and status.endswith(b"\n"),
        "incomplete monitor",
    )

    def fields(pairs):
        need(len(dict(pairs)) == len(pairs), "repeated status field")
        return dict(pairs)

    start, stop = (
        json.loads(line, object_pairs_hook=fields) for line in status.splitlines()
    )
    need(
        type(code) is int
        and code == 0
        and orphans == []
        and type(stop) is dict
        and set(stop) == {"exit-code"}
        and type(stop["exit-code"]) is int
        and stop["exit-code"] == 0,
        "unclean exit",
    )
    need(
        type(start) is dict
        and set(start) == {"child-pid", *(k + "-namespace" for k in NS)}
        and all(type(v) is int and v > 0 for v in start.values())
        and len(set(start.values())) == len(start),
        "namespace report",
    )
    return start


def _supervised(mount, env, module, expected):
    """Run the approved reader itself as namespace init, with no monitor child."""
    need(
        (module, expected) in [value[1:] for value in _ARCHIVES.values()],
        "wrong verifier",
    )
    need(
        set(mount) == {str(Path(sys.base_prefix)), "/src", "/receipts", "/venv"},
        "extra mount",
    )
    args = ["/venv/bin/python", "-s", "-B", "-c", _VERIFY, module, expected]
    root = {k: os.stat("/proc/self/ns/" + k).st_ino for k in NS}
    with ExitStack() as stack:
        out, err, monitor = (
            stack.enter_context(tempfile.TemporaryFile(dir="/dev/shm"))
            for _ in range(3)
        )
        cmd = [
            "/usr/bin/prlimit",
            "--core=0",
            "--fsize=134217728",
            "--as=12884901888",
            "--nofile=256",
            "--nproc=128",
            "--cpu=360",
            "--",
            "/usr/bin/bwrap",
            "--unshare-user",
            "--disable-userns",
            "--unshare-ipc",
            "--unshare-pid",
            "--unshare-net",
            "--unshare-uts",
            "--unshare-cgroup-try",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--as-pid-1",
            "--json-status-fd",
            str(monitor.fileno()),
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--symlink",
            "usr/bin",
            "/bin",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            str(256 << 20),
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
        ]
        for key, value in box._environment(env).items():
            cmd.extend(["--setenv", key, value])
        fds = [monitor.fileno()]
        for target, path in mount.items():
            need(path.resolve() == path and path.is_dir(), "unsafe reader mount")
            fds.append(box._mount(stack, path, False))
            cmd.extend(["--ro-bind-fd", str(fds[-1]), target])
        with reap.collector() as children:
            task = subprocess.Popen(
                [*cmd, "--", *args],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                pass_fds=tuple(fds),
                start_new_session=True,
                env={},
                cwd="/",
                umask=0o077,
            )
            try:
                code = task.wait(180)
            except BaseException:
                try:
                    os.killpg(task.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                task.wait()
                raise

        def read(f, limit):
            need(f.seek(0, os.SEEK_END) <= limit, "excessive output")
            f.seek(0)
            return f.read()

        data, stderr, status = (
            read(out, box._CAPTURE),
            read(err, box._CAPTURE),
            read(monitor, 4096),
        )

        if code:
            raise subprocess.CalledProcessError(
                code, "archived verifier", output=data, stderr=stderr
            )
        namespaces = validate(status, code, children)
        need(
            all(namespaces[k + "-namespace"] != v for k, v in root.items())
            and not stderr,
            "unclean reader process",
        )
        return data


def _regular(name):
    """Do not follow a link or trust a path a second time."""
    need(
        isinstance(name, Path)
        and name.is_absolute()
        and name.resolve(strict=True) == name,
        "untrusted release path",
    )
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        need(
            stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 64 << 20,
            "bad release size",
        )
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read((64 << 20) + 1)
        need(len(data) == info.st_size, "release changed")
        return data
    finally:
        os.close(fd)


def _stage(name, release, source):
    need(name in _ARCHIVES, "unapproved reader")
    pin, module, expected = _ARCHIVES[name]
    data = _regular(release)
    need(sha(data) == pin, "source archive does not match the approved release")
    source.mkdir(mode=0o700)
    found = set()
    size = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for i in archive.infolist():
            parts = PurePosixPath(i.filename).parts
            need(
                parts
                and parts[0] == "IronMule"
                and ".." not in parts
                and "\\" not in i.filename
                and not stat.S_ISLNK(i.external_attr >> 16),
                "unsafe source path",
            )
            if i.is_dir() or not i.filename.endswith(".py"):
                continue
            size += i.file_size
            need(
                size <= 128 << 20 and len(parts) > 1 and parts not in found,
                "invalid source layout",
            )
            found.add(parts)
            target = source.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(archive.read(i))
    need((source / "lab/portable_gpu" / (module + ".py")).is_file(), "missing verifier")
    return module, expected


def _run(prior, release, lesson, rows, raw):
    need(
        sys.flags.no_user_site and sys.flags.dont_write_bytecode and __debug__,
        "use a trusted Python process with -s -B",
    )
    need(
        prior in _ARCHIVES and lesson == _ARCHIVES[prior][2],
        "wrong lesson for approved release",
    )
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        root = Path(folder)
        module, expected = _stage(prior, release, root / "src")
        evidence = root / "receipts"
        evidence.mkdir(mode=0o700)
        (evidence / "linked.json").write_bytes(encode(rows))
        for digest, data in {sha(v): v for v in raw.values()}.items():
            (evidence / digest).write_bytes(data)
        runtime = Path(sys.base_prefix)
        # No GPU, journal, live source, API, compiler inputs or writable host mount.
        mounts = {
            str(runtime): runtime,
            "/venv": Path(sys.prefix),
            "/src": root / "src",
            "/receipts": evidence,
        }
        env = {
            "PYTHONPATH": "/src",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        result = _supervised(mounts, env, module, expected)
        receipt = {
            "name": prior,
            "inputs": len(raw),
            "lesson": lesson,
            "read_only": True,
        }
        need(
            result == encode(receipt) + b"\n",
            "historical verification failed",
        )


def _prove(db, study, rows, lesson, release):
    """Prove the current local links and replay the old verifier in its release."""
    chain = replay._local(
        rows,
        (
            study.FROM + "_evidence",
            study.FROM + "_lesson",
            study.NAME + "_evidence",
            study.NAME + "_lesson",
        ),
    )
    base, _, proof, tip = chain
    need(sha(encode(tip["payload"])) == lesson, "untrusted predecessor lesson")
    raw = replay._evidence(db, proof, study.PINS | study.INPUTS)
    inherited = db.read_artifacts(base["id"], list(study.INPUTS))
    need(inherited == {k: raw[k] for k in study.INPUTS}, "inconsistent stored input")
    # Verify both parent and tip artifacts locally. The read-only process
    # will recheck their pinned hashes and all study links from scratch.
    _run(study.NAME, release, lesson, chain, raw)
    return raw, tip["payload"]


def recall(study, root, *, checkpoint, lesson, database_sha256, release):
    """Read an authenticated archived research tip, including on a later checkout."""
    stage = root / "experience"
    need(
        all((stage / k).is_file() for k in (store.KEY, store.DB)),
        "missing saved journal",
    )
    need(
        isinstance(database_sha256, str) and store.DIGEST.fullmatch(database_sha256),
        "missing database pin",
    )
    recover_interrupted(stage, checkpoint, database_sha256=database_sha256)
    with study.p.locked(root) as db:
        need(
            encode(db.verify()) == encode(checkpoint)
            and sha((stage / store.DB).read_bytes()) == database_sha256,
            "wrong local checkpoint",
        )
        result = _prove(db, study, list(db.entries()), lesson, release)
        need(
            encode(db.verify()) == encode(checkpoint)
            and sha((stage / store.DB).read_bytes()) == database_sha256,
            "journal changed",
        )
        return result


def remember(study, root, folder, *, checkpoint, lesson, release):
    """Same paired transaction with an isolated, release-bound parent proof."""
    need(
        study.prior.NAME in _ARCHIVES
        and study.PARENT == _ARCHIVES[study.prior.NAME][2],
        "unsupported archive",
    )
    raw = study.read(folder)
    need(
        {k: sha(v) for k, v in raw.items()} == study.PINS | study.INPUTS,
        "unbound grouped evidence",
    )
    candidate = replay._advice(study, raw, lesson)
    need(
        study.NAME != study.FROM == study.prior.NAME
        and not study.PINS.keys() & study.INPUTS.keys(),
        "aliased study",
    )
    need(
        all((root / "experience" / k).is_file() for k in (store.KEY, store.DB)),
        "missing baseline",
    )
    recover_interrupted(root / "experience", checkpoint)
    with study.p.locked(root) as db:
        head = db.verify()
        rows = list(db.entries())
        if encode(head) == encode(checkpoint):
            need(
                not any(
                    row["kind"]
                    in {
                        "cold." + study.NAME + "_evidence",
                        "cold." + study.NAME + "_lesson",
                    }
                    for row in rows
                ),
                "duplicate stage",
            )
            earlier, parent = _prove(db, study.prior, rows, study.PARENT, release)
            need(
                raw[study.PREDECESSOR] == encode(parent) + b"\n"
                and all(raw[k] == earlier[k] for k in study.INPUTS),
                "inconsistent inherited bytes",
            )
            head = paired._commit(db, study, checkpoint, rows[-2:], raw, candidate)
            rows = list(db.entries())
        else:
            paired._retry(db, rows, checkpoint)
            # Even a retry must supply the original source archive.
            need(
                sha(_regular(release)) == _ARCHIVES[study.prior.NAME][0],
                "wrong release on retry",
            )
        retrieved, result = replay._prove(db, study, rows, lesson)
        need(
            encode(head) == encode(db.verify())
            and raw == retrieved
            and encode(candidate) == encode(result),
            "different stored result",
        )
        return result
