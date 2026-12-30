"""An archived clock measurement must remain data through every journal path."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from lab.portable_gpu import dream_column_memory as journal

archive = Path(journal.__file__).parent / "results/q4k-host-race-20261230.json"
db, Memory = journal.db, journal.Memory


def test_forecast_dag_restarts_and_transfers_without_local_trust(tmp_path):
    store = Memory(tmp_path / "origin")
    other = Memory(tmp_path / "different-device")
    previous = store.append("previous", {}, {"champion": "unchanged"})
    raw = archive.read_bytes()
    receipt = journal.remember(store, raw)
    reopened = Memory(store.root)
    status = reopened.verify()
    assert status["entries"] == 20 and status["artifacts"] == 3
    assert receipt == journal.remember(reopened, raw)
    assert status == store.verify()
    assert next(store.entries())["id"] == previous
    observations = list(reopened.entries(kind=journal.KIND))
    ids = [r["id"] for r in observations]
    assert observations[9]["dependencies"] == ids[1:9]
    assert all(r["dependencies"] == [ids[9]] for r in observations[10:-1])
    assert observations[-1]["dependencies"] == [ids[0], *ids[9:-1]]
    assert reopened.read_artifact(ids[0], "study.json") == raw
    assert all(
        r["imported"]
        and r["origin"] == journal.SOURCE
        and r["payload"]["advisory_only"]
        and not r["payload"]["local_qualification"]
        for r in observations
    )
    reply = journal.recall(reopened)
    assert reply["next"] == "pause" and reply["max_proposals"] == 0
    assert not any(
        reply[k]
        for k in (
            "gpu",
            "service",
            "g2",
            "accepted",
            "cause_confirmed",
            "transfer_verified",
        )
    )
    package = reopened.export(tmp_path / "transfer.zip")
    assert other.import_file(package) == 20
    assert journal.recall(other) == reply
    assert status["origin"] != other.verify()["origin"]
    assert other.import_file(package) == 0
    assert journal.remember(other, raw) == receipt
    assert observations == list(other.entries(kind=journal.KIND))


def test_explain_forecast_loss_without_adapting_on_held_out_data(tmp_path):
    store = Memory(tmp_path / "diagnosis")
    raw = archive.read_bytes()
    receipt = journal.remember(store, raw)
    before = store.verify()
    details = journal.recall(store, explain=True)
    by_id = {r["panel"]: r for r in details["panels"]}
    assert details["counts"] == {
        "train": {"median": 1, "tail": 7, "median+tail": 9, "pass": 3},
        "holdout": {"median": 2, "tail": 7, "median+tail": 7, "pass": 4},
    }
    assert (
        not details["cause_confirmed"]
        and details["max_proposals"] == 0
        and not details["accepted"]
    )
    assert (
        details["forecast"]
        == next(r for r in store.entries() if r["payload"]["role"] == "forecast")[
            "payload"
        ]["forecast_sha"]
    )
    assert by_id[14]["decision"] == {
        "first": "both",
        "reference": "reuse",
        "tied": ["both", "reuse"],
        "forgone_ppm": 270506,
    }
    assert by_id[14]["outcomes"]["both"] == {
        "reason": "tail",
        "median": [],
        "tail": [["ABA", "wall", 0], ["ABA", "cpu", 0]],
    }
    assert by_id[14]["outcomes"]["reuse"]["reason"] == "pass"
    assert by_id[1]["interaction"] is None and "decision" not in by_id[1]
    measured, _ = journal.replay.review(raw)
    for x in measured:
        hit = by_id[x["panel"]]["interaction"]
        alternatives = x["trials"][:3]
        if not all(t["distinct"] for t in alternatives):
            assert hit is None
            continue
        below = 0
        for small, pair, both in zip(*(t["checks"] for t in alternatives), strict=True):
            left = (
                both["candidate_ns"][0] * small["control_ns"][0] * pair["control_ns"][0]
            )
            right = (
                both["control_ns"][0]
                * small["candidate_ns"][0]
                * pair["candidate_ns"][0]
            )
            below += left < right
        assert below == hit["below_product"]
    assert list(store.entries())[-1]["id"] == receipt and before == store.verify()


def test_interrupted_write_before_all_holdouts_rolls_back(tmp_path, monkeypatch):
    store = Memory(tmp_path / "interrupted")
    raw = archive.read_bytes()
    initial = store.verify()
    put = db.put

    def fail(conn, body, *args, **kwargs):
        key = put(conn, body, *args, **kwargs)
        if db.decode(body)["payload"]["role"] == "holdout":
            raise OSError("injected full disk")
        return key

    with monkeypatch.context() as env:
        env.setattr(db, "put", fail)
        with pytest.raises(OSError, match="full disk"):
            journal.remember(store, raw)
    assert Memory(store.root).verify() == initial
    with pytest.raises(ValueError):
        journal.remember(store, raw + b" ")
    assert store.verify() == initial
    journal.remember(store, raw)
    assert store.verify()["entries"] == 19


def test_refuse_partial_graph_and_damaged_artifact_even_on_reimport(tmp_path):
    raw = archive.read_bytes()
    head, body, files = journal.nodes(raw)[0]
    partial = Memory(tmp_path / "partial")
    with db.session(partial.root, write=True) as (conn, _):
        assert db.put(conn, body, files, imported=True) == head
    before = partial.verify()
    for operation in (
        lambda: journal.recall(partial),
        lambda: journal.remember(partial, raw),
    ):
        with pytest.raises(ValueError, match="partial or different study"):
            operation()
    assert partial.verify() == before
    full = Memory(tmp_path / "corrupt")
    journal.remember(full, raw)
    backup = full.backup(tmp_path / "private.zip")
    with closing(sqlite3.connect(full.root / db.DB)) as conn, conn:
        assert (
            conn.execute(
                "UPDATE blobs SET data=? WHERE digest=?",
                (raw[:-1], journal.replay.PIN),
            ).rowcount
            == 1
        )
    for operation in (
        lambda: journal.recall(full),
        lambda: journal.remember(full, raw),
    ):
        with pytest.raises(ValueError, match="damaged experience artifact"):
            operation()
    full.restore(backup)
    assert journal.recall(Memory(full.root))["max_proposals"] == 0
