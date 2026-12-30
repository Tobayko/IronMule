"""Real isolation and failure checks for the optional Linux CPU worker."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lab.portable_gpu.dream_inner105_sandbox import run

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not Path("/usr/bin/bwrap").exists(),
    reason="requires Linux bubblewrap",
)


def test_isolated_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("PARENT_CANARY", "outside")
    secret = tmp_path / "private"
    secret.write_text("outside")
    staged = tmp_path / "input"
    staged.mkdir()
    (staged / "file").write_text("staged")
    out = tmp_path / "result"
    out.mkdir(mode=0o700)
    code = """
import os, resource, sys
from pathlib import Path
assert 'PARENT_CANARY' not in os.environ
assert os.environ['OMP_NUM_THREADS']=='2'
assert Path('/src/file').read_text()=='staged'
assert not Path(sys.argv[1]).exists()
assert not Path('/workspace').exists()
assert not Path('/etc/passwd').exists()
assert resource.getrlimit(resource.RLIMIT_CORE)==(0,0)
assert resource.getrlimit(resource.RLIMIT_FSIZE)==(128<<20,128<<20)
assert os.getpid()<=4
for which,prev in zip(('net','pid','user','mnt','ipc'),sys.argv[2:]):
    assert os.readlink('/proc/self/ns/'+which)!=prev
try:
    Path('/src/file').write_text('mutated')
except OSError:
    pass
else:
    raise AssertionError('writable input')
Path('/out/result').write_text('ok')
print('verified')
"""
    ns = [
        os.readlink("/proc/self/ns/" + k) for k in ("net", "pid", "user", "mnt", "ipc")
    ]
    result = run(
        ["/usr/bin/python3", "-c", code, str(secret), *ns],
        {"/src": staged},
        out,
        env={"OMP_NUM_THREADS": "2"},
    )
    assert result.stdout == b"verified\n"
    assert (out / "result").read_text() == "ok" and (
        staged / "file"
    ).read_text() == "staged"
    with pytest.raises(ValueError):
        run(["true"], {}, out)


def test_refuse_dangerous_inputs(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    for mounts in (
        {"/": tmp_path},
        {"/src": Path("/")},
        {"/usr/bin": tmp_path},
        {"/src": link},
        {"/src/../etc": tmp_path},
        {"/src": tmp_path, "/src/in": tmp_path},
    ):
        with pytest.raises(ValueError):
            run(["true"], mounts)
    for name in ("RUNPOD_API_KEY", "IRONMULE_SECRET", "LD_PRELOAD", "HOME"):
        with pytest.raises(ValueError):
            run(["true"], {}, env={name: "disabled"})


def test_errors_and_timeout_terminate_descendants(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(["sh", "-c", "echo failed >&2; exit 17"], {})
    assert exc.value.returncode == 17 and exc.value.stderr == b"failed\n"
    out = tmp_path / "out"
    out.mkdir(mode=0o700)
    with pytest.raises(subprocess.TimeoutExpired):
        run(
            [
                "sh",
                "-c",
                "echo start >/out/start; (sleep 1; echo escaped >/out/late) & wait",
            ],
            {},
            out,
            timeout=0.5,
        )
    assert (out / "start").exists()
    time.sleep(0.7)
    assert not (out / "late").exists()
