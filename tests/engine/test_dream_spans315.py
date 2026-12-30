"""Data-loss barriers between a sealed lab history and the next observation."""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_spans315 as d


def empty(base, name, key=None):
    path = base / name
    path.mkdir(mode=0o700)
    if key is not None:
        shutil.copy(key / d.store.KEY, path / d.store.KEY)
    return path


def case(base):
    root, vault = empty(base, "origin"), empty(base, "vault")
    m = Memory(root)
    m.append(
        "evidence", {"device": "A"}, {"run": 1}, artifacts={"batch": b"a" * d.FRAME}
    )
    first = m.verify()
    seal = d.checkpoint(root, vault, previous=None, expected=first)
    return root, vault, m, first, seal


def test_recover_preserves_local_links_and_import_boundary(tmp_path):
    root, vault, m, a, first = case(tmp_path)
    foreign = Memory(empty(tmp_path, "deviceB"))
    k = foreign.append("candidate", {"device": "B"}, {"choice": 7})
    m.import_file(foreign.export(tmp_path / "import.zip"))
    m.append("observation", {"device": "A"}, {"run": 2}, dependencies=[k])
    b = m.verify()
    second = d.checkpoint(root, vault, previous=first, expected=b)
    assert d.checkpoint(root, vault, previous=first, expected=b) == second
    with pytest.raises(ValueError, match="duplicate"):
        d.checkpoint(root, vault, previous=second, expected=b)
    restored = empty(tmp_path, "restored", root)
    with pytest.raises(ValueError, match="superseded"):
        d.recover(restored, vault, seal=first, expected=a)
    with pytest.raises(ValueError, match="unexpected"):
        d.recover(restored, vault, seal=second, expected=a)
    d.recover(restored, vault, seal=second, expected=b)
    rebuilt = Memory(restored)
    assert list(rebuilt.entries()) == list(m.entries())
    assert rebuilt.verify() == b
    assert next(rebuilt.entries(kind="candidate"))["imported"] is True
    with pytest.raises(ValueError, match="existing"):
        d.recover(restored, vault, seal=second, expected=b)
    prev = empty(tmp_path, "prior", root)
    d.recover(prev, vault, seal=second, expected=a, offline_parent=first)
    assert Memory(prev).verify() == a


def test_no_fork_or_late_overwrite_from_racing_children(tmp_path):
    root, vault, _, a, first = case(tmp_path)
    branches = [empty(tmp_path, name, root) for name in ("left", "right")]
    for i, folder in enumerate(branches):
        d.recover(folder, vault, seal=first, expected=a)
        Memory(folder).append("decision", {}, {"choice": i})

    def race(folder):
        try:
            return d.checkpoint(
                folder, vault, previous=first, expected=Memory(folder).verify()
            )
        except ValueError as exc:
            assert "unexpected" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, branches))
    assert results.count(None) == 1
    winner = (vault / "HEAD").read_text()
    assert winner in results
    loser = branches[results.index(None)]
    Memory(loser).append("simulate", {}, {})
    with pytest.raises(ValueError, match="fork"):
        d.checkpoint(loser, vault, previous=winner, expected=Memory(loser).verify())
    assert (vault / "HEAD").read_text() == winner


def test_interrupted_head_swap_keeps_last_study_and_allows_exact_retry(
    tmp_path, monkeypatch
):
    root, vault, m, before, seal = case(tmp_path)
    m.append("later", {}, {"run": 2})
    after = m.verify()
    replace = os.replace

    def fail(src, dst):
        if dst == vault / "HEAD":
            raise OSError("no space")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="no space"):
            d.checkpoint(root, vault, previous=seal, expected=after)
    prior = empty(tmp_path, "clean", root)
    d.recover(prior, vault, seal=seal, expected=before)
    assert Memory(prior).verify() == before
    successor = d.checkpoint(root, vault, previous=seal, expected=after)
    assert successor != seal
    assert (vault / "HEAD").read_text() == successor


def test_no_publish_on_untrusted_receipt_truncation_or_frame_substitution(tmp_path):
    root, vault, _, expected, seal = case(tmp_path)
    dest = empty(tmp_path, "restore", root)
    wrong = empty(tmp_path, "foreign")
    Memory(wrong).verify()
    with pytest.raises(ValueError, match="foreign"):
        d.recover(wrong, vault, seal=seal, expected=expected)
    receipt = (vault / seal).read_bytes()
    frame = vault / json.loads(receipt[32:])["volumes"][0][0]
    for path in (vault / "HEAD", vault / seal, frame):
        raw = path.read_bytes()
        for bad in (raw[:-1], raw + raw, raw[:-1] + bytes([raw[-1] ^ 1])):
            path.write_bytes(bad)
            with pytest.raises(ValueError):
                d.recover(dest, vault, seal=seal, expected=expected)
            assert not (dest / d.store.DB).exists()
        path.write_bytes(raw)
    forged = bytes(32) + receipt[32:]
    name = d.store.sha(forged)
    (vault / name).write_bytes(forged)
    (vault / name).chmod(0o600)
    (vault / "HEAD").write_text(name)
    with pytest.raises(ValueError, match="damaged"):
        d.recover(dest, vault, seal=name, expected=expected)
    (vault / "HEAD").write_text(seal)
    os.link(frame, tmp_path / "alias")
    with pytest.raises(ValueError, match="unsafe"):
        d.recover(dest, vault, seal=seal, expected=expected)


def test_missing_anchor_nonprivate_folder_or_pending_wal_cannot_be_ignored(tmp_path):
    root, vault, _, expected, seal = case(tmp_path)
    vault.chmod(0o755)
    with pytest.raises(ValueError, match="unsafe"):
        d.checkpoint(root, vault, previous=None, expected=expected)
    vault.chmod(0o700)
    other = tmp_path / "linked"
    other.symlink_to(vault)
    with pytest.raises(ValueError, match="unsafe"):
        d.checkpoint(root, other, previous=None, expected=expected)
    dest = empty(tmp_path, "new", root)
    (dest / (d.store.DB + "-wal")).write_bytes(b"partial")
    with pytest.raises(ValueError, match="unsettled"):
        d.recover(dest, vault, seal=seal, expected=expected)
    (vault / "HEAD").unlink()
    with pytest.raises(ValueError, match="missing study anchor"):
        d.checkpoint(root, vault, previous=None, expected=expected)


def test_frame_allocations_are_bounded_before_decoding(tmp_path, monkeypatch):
    root, vault, _, _, _ = case(tmp_path)
    zero = d.codec.pack(d.ZERO, b"x" * (d.FRAME + d.codec.PAGE))
    name = d.store.sha(zero)
    (vault / name).write_bytes(zero)
    (vault / name).chmod(0o600)

    def never(*args):
        pytest.fail("must reject size before invoking the decoder")

    monkeypatch.setattr(d.codec, "restore", never)
    with pytest.raises(ValueError):
        d._stream(vault, {"volumes": [[name]], "bytes": d.FRAME}, never)
    # A huge authenticated input still must obey a fixed disk and memory cap.
    with (root / d.store.DB).open("r+b") as output:
        output.truncate(d.VOLUME * d.MAX_VOLUMES + d.codec.PAGE)
    with pytest.raises(ValueError):
        d._pack(root / d.store.DB, vault, None)
