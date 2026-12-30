"""Fail before entering a historical verifier on a false trust anchor."""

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
    with pytest.raises(ValueError, match="wrong lesson"):
        old._run("colpair386", tmp_path / "missing.zip", "a" * 64, [], {})
    assert not target.exists()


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
