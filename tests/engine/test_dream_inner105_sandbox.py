"""Real isolation and failure checks for the optional Linux CPU worker."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lab.portable_gpu.dream_inner105_sandbox import run
from lab.portable_gpu.dream_reap115 import collector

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
    # A nested bwrap monitor can leave its PID namespace init for the
    # outer process to reap. Give each deliberate failure its own owner,
    # never the pytest worker (which may have unrelated threads).
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['_exercise_failures'](pathlib.Path(sys.argv[2]))",
         str(Path(__file__).resolve()), str(tmp_path)],
        check=True, timeout=20, cwd=Path(__file__).resolve().parents[2],
        env={"PATH": os.defpath},
    )


def _exercise_failures(tmp_path):
    with collector() as failed:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            run(["sh", "-c", "echo failed >&2; exit 17"], {})
    assert exc.value.returncode == 17 and exc.value.stderr == b"failed\n"
    # The monitor already delivered the exact exit and stderr above.
    # --die-with-parent can kill its exiting namespace init before reap.
    assert failed in ([], [17], [-signal.SIGKILL]), failed
    out = tmp_path / "out"
    out.mkdir(mode=0o700)
    with collector() as timed_out:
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
    assert timed_out in ([], [-signal.SIGKILL]), timed_out
    assert (out / "start").exists()
    time.sleep(0.7)
    assert not (out / "late").exists()
