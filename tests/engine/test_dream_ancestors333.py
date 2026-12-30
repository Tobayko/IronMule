"""Exercise deep rollback of authenticated studies without any production handle."""

import json
import shutil

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_ancestors333 as a


def empty(base, name, source=None):
    root = base / name
    root.mkdir(mode=0o700)
    if source:
        shutil.copy(source / a.s.KEY, root / a.s.KEY)
    return root


def history(base):
    local = empty(base, "local")
    m = Memory(local)
    vault = empty(base, "vault")
    seals = []
    for i in range(4):
        m.append(
            "observation",
            {"device": "A"},
            {"n": i},
            artifacts={"route": bytes([i]) * 100_000},
        )
        proof = m.verify()
        mark = a.frames.checkpoint(
            local, vault, previous=seals[-1][0] if seals else None, expected=proof
        )
        seals.append((mark, proof))
    return local, vault, seals


def args(seals):
    return {
        "tip": seals[-1][0],
        "current": seals[-1][1],
        "ancestor": seals[0][0],
        "expected": seals[0][1],
    }


def test_restore_oldest_despite_damage_confined_to_newer_frame(tmp_path):
    local, vault, seals = history(tmp_path)
    dest = empty(tmp_path, "offline", local)
    newest = json.loads((vault / seals[-1][0]).read_bytes()[32:])
    latest = vault / newest["volumes"][-1][-1]
    latest.write_bytes(latest.read_bytes()[:-1])
    with pytest.raises(ValueError):
        a.frames.recover(dest, vault, seal=seals[-1][0], expected=seals[-1][1])
    result = a.recover_offline(dest, vault, **args(seals))
    assert result["hops"] == 3 and result["offline"] and not result["adopt"]
    assert a.s.sha((dest / a.s.DB).read_bytes()) == result["image"]
    assert Memory(dest).verify() == seals[0][1]
    assert Memory(local).verify() == seals[-1][1]
    assert (vault / "HEAD").read_text() == seals[-1][0]
    with pytest.raises(ValueError, match="key-only"):
        a.recover_offline(dest, vault, **args(seals))


def test_unrelated_or_incomplete_lineage_never_publishes(tmp_path, monkeypatch):
    local, vault, seals = history(tmp_path)
    dest = empty(tmp_path, "offline", local)
    claim = args(seals)
    for k, v in (
        ("ancestor", "f" * 64),
        ("ancestor", claim["tip"]),
        ("tip", seals[1][0]),
        ("expected", claim["current"]),
        ("current", claim["expected"]),
    ):
        with pytest.raises(ValueError):
            a.recover_offline(dest, vault, **{**claim, k: v})
    with monkeypatch.context() as m:
        m.setattr(a, "MAX_HOPS", 2)
        with pytest.raises(ValueError, match="bound"):
            a.recover_offline(dest, vault, **claim)
    path = vault / seals[1][0]
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        a.recover_offline(dest, vault, **claim)
    assert list(dest.iterdir()) == [dest / a.s.KEY]


def test_crash_and_changed_pointer_leave_no_recovered_database(tmp_path, monkeypatch):
    local, vault, seals = history(tmp_path)
    dest = empty(tmp_path, "offline", local)
    claim = args(seals)
    with monkeypatch.context() as m:

        def crash(*args):
            raise OSError("publication failed")

        m.setattr(a.os, "replace", crash)
        with pytest.raises(OSError, match="publication"):
            a.recover_offline(dest, vault, **claim)
    assert set(dest.iterdir()) == {dest / a.s.KEY}
    stream = a.frames._stream

    def changed(*args):
        stream(*args)
        (vault / "HEAD").write_text(seals[1][0])

    monkeypatch.setattr(a.frames, "_stream", changed)
    with pytest.raises(ValueError, match="changed"):
        a.recover_offline(dest, vault, **claim)
    assert set(dest.iterdir()) == {dest / a.s.KEY}
