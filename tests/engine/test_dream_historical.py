"""Fail before entering a historical verifier on a false trust anchor."""

import subprocess
import sys
from pathlib import Path

import pytest

from lab.portable_gpu import dream_historical as old


def test_reject_repack_rename_or_link_before_starting_a_reader(tmp_path):
    target = tmp_path / "do-not-extract"
    file = tmp_path / "source.zip"
    file.write_bytes(b"PK\x03\x04" + b"not the approved program")
    ref = tmp_path / "link.zip"
    ref.symlink_to(file)
    fifo = tmp_path / "not-a-file"
    fifo.mkdir()
    for source in (file, ref, fifo, Path("source.zip")):
        with pytest.raises(ValueError):
            old._stage("colpair386", source, target)
        assert not target.exists()
    with pytest.raises(ValueError, match="unapproved reader"):
        old._stage("unregistered", tmp_path / "missing.zip", target)
    assert not target.exists()


@pytest.mark.parametrize(
    "flags,reason",
    [([], "use a trusted Python process"), (["-B"], "wrong lesson for approved release")],
)
def test_reader_checks_process_then_lesson_before_opening_archive(tmp_path, flags, reason):
    # -I ignores the test runner's environment and disables the user site.
    # Only the second interpreter may reach the lesson check.
    root = Path(__file__).resolve().parents[2]
    command = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from lab.portable_gpu import dream_historical
try:
    dream_historical._run("colpair386", Path("missing.zip"), "a" * 64, [], {})
except ValueError as exc:
    print(exc)
else:
    raise AssertionError("unapproved lesson accepted")
"""
    proc = subprocess.run(
        [sys.executable, "-I", *flags, "-c", command, str(root)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert reason in proc.stdout
    assert not list(tmp_path.iterdir())


def test_subordinate_process_or_unclean_namespace_exit_is_never_a_success():
    receipt = {
        "child-pid": 9123,
        **{k + "-namespace": j + 100 for j, k in enumerate(old.NS)},
    }
    packet = old.encode(receipt) + b'\n{"exit-code":0}\n'
    assert old.validate(packet, 0, []) == receipt
    for status, exitcode, rest in (
        (packet, 0, [0]),
        (packet, 0, [-9]),
        (packet, 1, []),
        (packet.replace(b":0}", b":1}"), 0, []),
        (packet.replace(b":0}", b':0,"exit-code":0}'), 0, []),
        (packet[:-1], 0, []),
        (packet.replace(b"9123", b"100"), 0, []),
    ):
        with pytest.raises(ValueError):
            old.validate(status, exitcode, rest)
