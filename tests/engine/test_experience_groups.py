"""A grouped read must preserve single-item integrity and provenance."""

import sqlite3

import pytest

from ironmule import experience


def test_one_complete_scan_distinct_blobs_and_no_cross_call_cache(
    tmp_path, monkeypatch
):
    memory = experience.Memory(tmp_path / "source")
    key = memory.append(
        "trial", {}, {}, artifacts={"a": b"a", "alias": b"a", "b": b"b"}
    )
    later = memory.append(
        "trial", {}, {"ok": False}, artifacts={"c": b"c"}, dependencies=[key]
    )
    calls = []
    scan, blob = experience.scan, experience.blob

    def audit_scan(db, origin):
        rows = scan(db, origin)
        calls.append(("scan", [r["id"] for r in rows]))
        return rows

    def audit_blob(db, digest):
        data = blob(db, digest)
        calls.append(("blob", data))
        return data

    monkeypatch.setattr(experience, "scan", audit_scan)
    monkeypatch.setattr(experience, "blob", audit_blob)
    got = memory.read_artifacts(key, ["b", "a", "alias"])
    assert list(got.items()) == [("b", b"b"), ("a", b"a"), ("alias", b"a")]
    assert calls == [("scan", [key, later]), ("blob", b"b"), ("blob", b"a")]
    calls.clear()
    with pytest.raises(KeyError):
        memory.read_artifacts(key, ["a", "c"])
    assert calls == [("scan", [key, later])]
    with sqlite3.connect(memory.root / "experience.sqlite3") as db:
        db.execute("UPDATE blobs SET data = ? WHERE data = ?", (b"tamper", b"a"))
    with pytest.raises(ValueError, match="artifact"):
        memory.read_artifacts(key, ("b", "alias"))
    with pytest.raises(ValueError, match="artifact"):
        memory.read_artifact(key, "a")


def test_later_corruption_and_signed_recovery(tmp_path):
    memory = experience.Memory(tmp_path / "source")
    key = memory.append("trial", {"device": "A"}, {}, artifacts={"x": b"1", "y": b"2"})
    recent = memory.append(
        "trial", {"device": "B"}, {"passed": False}, dependencies=[key]
    )
    backup = memory.backup(tmp_path / "signed.zip")
    with sqlite3.connect(memory.root / "experience.sqlite3") as db:
        db.execute("UPDATE records SET body = ? WHERE id = ?", (b"{}", recent))
    with pytest.raises(ValueError, match="chain"):
        memory.read_artifacts(key, ["x", "y"])
    memory.restore(backup)
    reopened = experience.Memory(memory.root)
    assert reopened.read_artifacts(key, ["x", "y"]) == {"x": b"1", "y": b"2"}
    other = experience.Memory(tmp_path / "other")
    archive = reopened.export(tmp_path / "data.zip")
    assert other.import_file(archive) == 2
    assert other.read_artifacts(key, ["x", "y"]) == {"x": b"1", "y": b"2"}
    assert other.import_file(archive) == 0
    assert all(r["imported"] for r in other.entries())
    assert other.verify()["origin"] != reopened.verify()["origin"]


def test_no_implicit_names_or_other_observations(tmp_path):
    memory = experience.Memory(tmp_path / "source")
    key = memory.append("trial", {}, {}, artifacts={"a": b"one"})
    for names in (["a", "a"], [], ("a", 1), [None]):
        with pytest.raises(ValueError):
            memory.read_artifacts(key, names)
    for names in ("a", b"a", {"a"}, {"a": 0}, iter(["a"])):
        with pytest.raises(TypeError):
            memory.read_artifacts(key, names)
    for record, names in [(key, ["../a"]), (key, ["payload"]), ("0" * 64, ["a"])]:
        with pytest.raises(KeyError):
            memory.read_artifacts(record, names)
