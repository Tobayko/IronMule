"""Exercise persistence and provenance through the public experience API."""

import sqlite3

import pytest

from ironmule.experience import Memory


def test_reopen_and_merge_preserve_integrity_and_provenance(tmp_path):
    root, other = tmp_path / "source", tmp_path / "other"
    memory = Memory(root)
    first = memory.append("trial", {"machine": "a"}, {"passed": False}, artifacts={"log": b"failed"})
    second = Memory(root).append("trial", {"machine": "b"}, {"passed": True}, dependencies=[first])
    assert [row["id"] for row in Memory(root).entries(scope={"machine": "b"})] == [second]
    assert memory.verify()["entries"] == 2

    archive = memory.export(tmp_path / "portable.zip")
    destination = Memory(other)
    assert destination.import_file(archive) == 2
    assert destination.import_file(archive) == 0
    assert all(row["imported"] for row in destination.entries())
    assert destination.read_artifact(first, "log") == b"failed"


def test_corrupt_blob_blocks_append_and_signed_backup_restores(tmp_path):
    root = tmp_path / "memory"
    memory = Memory(root)
    key = memory.append("trial", {}, {}, artifacts={"log": b"working"})
    backup = memory.backup(tmp_path / "backup.zip")
    original = memory.verify()

    with sqlite3.connect(root / "experience.sqlite3") as connection:
        connection.execute("UPDATE blobs SET data = ?", (b"tampered",))
    with pytest.raises(ValueError, match="artifact"):
        memory.verify()
    with pytest.raises(ValueError, match="artifact"):
        memory.append("trial", {}, {"more": True})

    memory.restore(backup)
    assert memory.verify() == original
    assert memory.read_artifact(key, "log") == b"working"
    assert not next(memory.entries())["imported"]

    foreign = Memory(tmp_path / "foreign")
    foreign.append("trial", {}, {})
    with pytest.raises(ValueError, match="wrong journal key"):
        foreign.restore(backup)


def test_failed_append_never_publishes_artifacts(tmp_path):
    memory = Memory(tmp_path / "memory")
    with pytest.raises(ValueError, match="dependency"):
        memory.append("trial", {}, {}, artifacts={"log": b"unused"}, dependencies=["0" * 64])
    assert memory.verify()["entries"] == memory.verify()["artifacts"] == 0
