"""Check the dedicated Linux coordinator without launching a model or a sandbox."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper")
def test_collect_orphan_on_failure_and_leave_foreign_child_alone():
    code = """
import ctypes,os,subprocess,sys
from lab.portable_gpu.dream_reap115 import collector
def saved():
    value=ctypes.c_int()
    assert ctypes.CDLL(None).prctl(37,ctypes.byref(value),0,0,0)==0
    return value.value
prior=saved()
with subprocess.Popen([sys.executable,'-c','pass']) as child:
    try:
        with collector():
            raise AssertionError("borrowed child")
    except RuntimeError as err:
        assert 'dedicated' in str(err)
    assert child.wait()==0
try:
    with collector() as result:
        assert saved()==1
        pid=os.fork()
        if pid==0:
            try:
                if os.fork()==0:
                    os._exit(7)
            finally:os._exit(0)
        assert os.waitpid(pid,0)==(pid,0)
        raise ValueError("trial failed")
except ValueError:
    assert result==[7] and saved()==prior
else:
    raise AssertionError("exception swallowed")
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        check=True,
        timeout=10,
        env={"PATH": os.defpath, "PYTHONPATH": os.getcwd()},
    )
