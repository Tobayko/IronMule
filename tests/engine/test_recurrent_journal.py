"""Audit the entire CPU lineage without a GPU, network, model download or private key."""

from __future__ import annotations

import json
import sqlite3

import pytest

from ironmule._experience_store import DB, encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import recurrent_archive as sealed
from lab.portable_gpu import recurrent_journal as j
from lab.portable_gpu import recurrent_receipts as rc


@pytest.fixture(scope="module")
def bundle():
    return rc.document(sealed.DATA, 2 << 20, sealed.PIN)


def test_verifiable_forecast_and_failure_on_both_orders(bundle):
    report = sealed.audit(bundle)
    assert len(report["axes"]) == len(set(report["axes"])) == 84
    assert report["unseen"]["forecast_post_hoc"] and not report["transfer"]["forecast_post_hoc"]
    assert report["unseen"]["trained_state"] == report["transfer"]["forecast"]["state"]
    assert report["unseen"]["trained_state"] != report["state"]
    assert report["teacher"]["selected"] == 6 and report["teacher"]["simulated"]
    info = sealed.brief(report)
    assert info["outcome"] == "pause" and info["watcher_vote"] is None
    assert not any(info[k] for k in ("g2", "qualification", "adopt", "deploy", "launch_authorized"))
    assert info["unseen"]["correct"] == 378 and info["unseen"]["responses"] == 414
    target = info["transfer"]
    assert (target["correct"], target["responses"]) == (618, 648)
    assert target["ttft_regressions"] == target["outside_decode"] == 14
    assert target["main_triplets_identical"] == 20
    assert target["calls"] == {"A": 1250, "B": 602, "AA": 1250}
    assert target["verified_extra_tokens"] == 4760
    assert target["axis_mae"]["model"] > target["axis_mae"]["median"]
    assert not report["transfer"]["scores"]["model_advantage_established"]


def test_rehashed_favorable_edits_cannot_replace_the_forecast_or_traces(bundle, tmp_path):
    changed = json.loads(encode(bundle))
    changed["observations"]["forecast"]["transfer"]["projected"][0] = 0.99
    with pytest.raises(ValueError, match="bundle"):
        j.remember(tmp_path / "advice", changed, **sealed.OPTIONS)
    assert not (tmp_path / "advice").exists()
    # Even bypassing the outer container in the test, the original training and
    # terminal anchors still bind both independent controls and the forecast.
    with pytest.raises(ValueError, match="stale forecast"):
        j.before(changed["observations"], rc.Tape(record=changed["transcript"]))
    subset = changed["observations"]["transfer"]
    del subset["1-AA-copy_16.json"]
    with pytest.raises(ValueError, match="missing member"):
        j.r.read(subset, rc.Tape(record=changed["transcript"]), "transfer", 6, anchors=sealed.TRANSFER)


def test_crash_recovery_duplicate_import_and_corrupt_payload(bundle, tmp_path, monkeypatch):
    folder = tmp_path / "local"
    store = Memory(folder)
    original = Memory.append

    def interrupt(memory, kind, scope, payload, **kw):
        if payload["stage"] == "transfer":
            raise OSError("interruption")
        return original(memory, kind, scope, payload, **kw)

    with monkeypatch.context() as m:
        m.setattr(Memory, "append", interrupt)
        with pytest.raises(OSError, match="interruption"):
            j.remember(folder, bundle, **sealed.OPTIONS)
    assert store.verify()["entries"] == 3
    with pytest.raises(ValueError, match="uncommitted"):
        j.resume(folder, **sealed.OPTIONS)
    key = j.remember(folder, bundle, **sealed.OPTIONS)
    assert key == j.remember(folder, bundle, **sealed.OPTIONS)
    assert store.verify()["entries"] == 5
    assert j.resume(folder, **sealed.OPTIONS)[0] == key
    with pytest.raises(ValueError, match="uncommitted"):
        j.resume(folder, pin=sha(b"other hardware"), transfer_pins=sealed.TRANSFER)
    foreign = Memory(tmp_path / "foreign")
    assert foreign.import_file(store.export(tmp_path / "data.bin")) == 5
    with pytest.raises(ValueError, match="uncommitted"):
        j.resume(foreign.root, **sealed.OPTIONS)
    backup = store.backup(tmp_path / "backup.bin")
    with sqlite3.connect(folder / DB) as db:
        db.execute("UPDATE records SET body = ? WHERE id = ?", (b"{}", key))
    db.close()
    with pytest.raises(ValueError):
        j.resume(folder, **sealed.OPTIONS)
    store.restore(backup)
    assert j.resume(folder, **sealed.OPTIONS)[0] == key


def test_stale_model_state_even_in_a_valid_local_chain_is_refused(bundle, tmp_path):
    folder = tmp_path / "branch"
    store = Memory(folder)
    parent = store.append(j.KIND, j._scope(sealed.PIN),
                          {"stage": "calibration", "state": sha(b"stale")})
    with pytest.raises(ValueError, match="foreign or stale"):
        j.remember(folder, bundle, **sealed.OPTIONS)
    assert [r["id"] for r in store.entries()] == [parent]
