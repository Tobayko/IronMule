"""Supervisor life cycle only. Tiny synthetic frames cannot enter the real panel."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ironmule._experience_store import DB, encode, sha
from lab.portable_gpu import profile_y_session as s

STUDY = sha(b"synthetic test study")
DEVICE = sha(b"test device")
RAW = b"synthetic bytes, not a zip"


def _local(tmp_path):
    return s.Review(tmp_path, study=STUDY, device=DEVICE)


@pytest.fixture()
def started(tmp_path, monkeypatch):
    review = _local(tmp_path)
    seen = []

    def bind(path, pin, challenge, device):
        assert path == tmp_path and pin == s.PIN and device == DEVICE
        seen.append(challenge)

    monkeypatch.setattr(s.panel, "_bound", bind)
    begin, (pin, nonce, gpu) = review.begin(tmp_path)
    assert pin == s.PIN and seen == [nonce] and gpu == DEVICE
    received = tmp_path / "received.zip"
    received.write_bytes(RAW)

    def grade(archive, digest, root, previous, *, pin, challenge, device):
        assert (
            root == previous == tmp_path
            and pin == s.PIN
            and device == gpu
            and challenge == nonce
        )
        assert (
            archive.read_bytes() == RAW and digest == sha(RAW) and archive != received
        )
        cells = [
            {
                "rows": n,
                "block": b,
                "order": order,
                "case": i,
                "gain": 0.1,
                "B": 10,
                "spread": {"A": 0.1, "B": 0.2, "AA": 0.3},
                "p95": {"A": 12, "B": 13, "AA": 11},
            }
            for n in s.panel.ROWS
            for b in range(3)
            for order in s.panel.ORDERS
            for i in range(3)
        ]
        cells[-1]["gain"] = 0
        return {
            "hardware": {"device_sha256": gpu},
            "receipt": digest,
            "version": s.panel.VERSION,
            "manifest": pin,
            "comparisons": cells,
            "diagnostics": s.panel._diagnostics(cells),
            **s.panel._summary(cells),
        }

    monkeypatch.setattr(s.panel, "verify", grade)
    return review, begin, received


@pytest.fixture()
def recorded(started, tmp_path):
    review, begin, received = started
    captured = review.capture(begin, sha(RAW))
    key = review.record(captured, received, tmp_path, tmp_path)
    return review, key


def test_separate_instances_can_only_commit_one_transport_digest(started, tmp_path):
    review, begin, received = started

    def race(k):
        try:
            return _local(tmp_path).capture(begin, sha(bytes([k])))
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = [i for i in pool.map(race, range(4)) if i]
    assert len(ids) == 1
    assert [r["id"] for r in review.memory.entries()] == [begin, ids[0]]
    with pytest.raises(FileExistsError):
        _local(tmp_path).begin(tmp_path)
    with pytest.raises(ValueError, match="archive changed"):
        review.record(ids[0], received, tmp_path, tmp_path)


def test_torn_transfer_then_restart_can_only_resume_same_receipt(started, tmp_path):
    review, begin, received = started
    captured = review.capture(begin, sha(RAW))
    with pytest.raises(ValueError):
        review.capture(begin, sha(b"replacement"))
    received.write_bytes(RAW[:-1])
    with pytest.raises(ValueError, match="archive changed"):
        review.record(captured, received, tmp_path, tmp_path)
    assert review.memory.verify()["entries"] == 2
    received.write_bytes(RAW)
    key = _local(tmp_path).record(captured, received, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="stale"):
        review.record(captured, received, tmp_path, tmp_path)
    received.write_bytes(b"discarded after receipt")
    first = review.replay(key, tmp_path, tmp_path)
    again = _local(tmp_path).replay(key, tmp_path, tmp_path)
    assert first["isolated_pick"] is None and first["ties"] == 1
    assert not first["g2"] and not first["serving_authorized"]
    assert encode(first) == encode(again) and review.memory.verify()["entries"] == 3


@pytest.mark.parametrize(
    "bad", ["", None, "0" * 64, s.PIN, DEVICE, STUDY, s.panel.BUILD, 1]
)
def test_bad_transport_identity_cannot_bind(started, bad):
    review, begin, _ = started
    with pytest.raises(ValueError):
        review.capture(begin, bad)
    assert len(list(review.memory.entries())) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("receipt", "e" * 64),
        ("manifest", "a" * 64),
        ("hardware", {"device_sha256": "e" * 64}),
        ("version", "fixed-k"),
        ("isolated_pick", "bounded-y"),
        ("ties", 0),
        ("wins", 198),
        ("g2", True),
        ("serving_authorized", True),
        ("diagnostics", {}),
    ],
)
def test_regrade_cannot_switch_evidence_or_grant_authority(
    recorded, tmp_path, monkeypatch, field, value
):
    review, key = recorded
    old = s.panel.verify
    monkeypatch.setattr(
        s.panel, "verify", lambda *a, **kw: {**old(*a, **kw), field: value}
    )
    with pytest.raises(ValueError, match="inconsistency"):
        review.replay(key, tmp_path, tmp_path)


def test_device_change_wrong_anchor_and_study_change_are_not_replays(
    recorded, tmp_path
):
    review, key = recorded
    wrong = s.Review(tmp_path, study=STUDY, device=sha(b"other card"))
    with pytest.raises(ValueError, match="scope"):
        wrong.replay(key, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="stale"):
        review.replay(sha(b"untrusted anchor"), tmp_path, tmp_path)
    foreign = s.Review(tmp_path, study=sha(b"other run"), device=DEVICE)
    with pytest.raises(ValueError, match="missing study"):
        foreign.replay(key, tmp_path, tmp_path)
    assert not foreign.root.exists()


def test_imported_journal_cannot_supply_a_local_replay(recorded, tmp_path):
    review, key = recorded
    foreign = _local(tmp_path / "foreign")
    # Match Review.begin. Import creates only the observations directory
    # privately, leaving intermediate paths to the process umask.
    foreign.root.mkdir(mode=0o700, parents=True)
    archive = review.memory.export(tmp_path / "copy.zip")
    assert foreign.memory.import_file(archive) == 3
    with pytest.raises(ValueError, match="provenance"):
        foreign.replay(key, tmp_path, tmp_path)


def test_replay_rejects_nonprivate_study_even_with_local_journal(recorded, tmp_path):
    review, key = recorded
    review.root.chmod(0o750)
    with pytest.raises(ValueError, match="experience directory must be private"):
        review.replay(key, tmp_path, tmp_path)


def test_authenticated_restore_after_corruption_preserves_old_veto(recorded, tmp_path):
    review, key = recorded
    backup = review.memory.backup(tmp_path / "backup.zip")
    db = review.memory.root / DB
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE blobs SET data = ?", (b"damaged",))
    conn.close()
    with pytest.raises(ValueError):
        review.replay(key, tmp_path, tmp_path)
    review.memory.restore(backup)
    assert _local(tmp_path).replay(key, tmp_path, tmp_path)["isolated_pick"] is None


def test_restore_to_earlier_snapshot_requires_the_external_anchor(started, tmp_path):
    review, begin, path = started
    old = review.memory.backup(tmp_path / "old.zip")
    second = review.capture(begin, sha(RAW))
    key = review.record(second, path, tmp_path, tmp_path)
    current = review.memory.backup(tmp_path / "finished.zip")
    review.memory.restore(old)
    with pytest.raises(ValueError, match="stale"):
        review.replay(key, tmp_path, tmp_path)
    review.memory.restore(current)
    assert review.replay(key, tmp_path, tmp_path)["ties"] == 1


def test_symlink_cannot_substitute_measurement_or_state(started, tmp_path):
    review, begin, received = started
    second = review.capture(begin, sha(RAW))
    link = tmp_path / "link"
    link.symlink_to(received)
    with pytest.raises(ValueError, match="archive type"):
        review.record(second, link, tmp_path, tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(Path(tmp_path), target_is_directory=True)
    with pytest.raises(ValueError, match="parent"):
        _local(alias)
