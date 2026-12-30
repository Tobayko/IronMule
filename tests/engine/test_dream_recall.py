"""Verify the boundary between archived observations and a new Dream study."""

import multiprocessing
import os
import sys
from types import SimpleNamespace

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from ironmule.experience_recovery import recover_interrupted
from lab.portable_gpu import dream_group_record, dream_recall, dream_stream


def _journal(root, *, inherited=b"old", mislink=False, authority=False):
    root.mkdir(mode=0o700)
    db = Memory(root / "experience")
    parent = {"next": "pause"}
    data = {"plan": b"old", "trial": b"result", "prior": encode(parent) + b"\n"}
    pins = {"trial": sha(data["trial"]), "prior": sha(data["prior"])}
    inputs = {"plan": sha(data["plan"])}
    module = SimpleNamespace(
        p=dream_stream,
        MODULES=(),
        OTHER={},
        NAME="new",
        FROM="old",
        PINS=pins,
        prior=SimpleNamespace(PINS={"plan": sha(inherited)}, INPUTS={}),
        INPUTS=inputs,
        PREDECESSOR="prior",
        PARENT=sha(encode(parent)),
        TRIAL="trial",
    )
    deny = dream_stream.plan.DENY
    advice = dict(
        deny,
        next="pause",
        measurement_qualified=False,
        max_proposals=0,
        advisory_only=True,
        prior=module.PARENT,
        g2=authority,
        identity=sha(encode(inputs)),
        trial=pins["trial"],
    )
    module.reconcile = lambda raw: raw == data
    module.diagnose = lambda correct: advice if correct else {}
    scope = dream_stream.scope()
    old = db.append(
        "cold.old_evidence",
        {},
        {"pins": module.prior.PINS},
        artifacts={"plan": inherited},
    )
    lesson = db.append("cold.old_lesson", {}, parent, dependencies=[old])
    links = [lesson, old]
    proof = db.append(
        "cold.new_evidence",
        scope,
        dict(deny, inputs=inputs, pins=pins),
        artifacts=data,
        dependencies=links[::-1] if mislink else links,
    )
    db.append("cold.new_lesson", scope, advice, dependencies=[proof, *links])
    return module, db, data, advice


def test_recall_requires_live_external_checkpoint_and_matching_lesson(tmp_path):
    root = tmp_path / "study"
    module, db, data, advice = _journal(root)
    checkpoint, lesson = db.verify(), sha(encode(advice))
    assert dream_recall.recall(module, root, checkpoint=checkpoint, lesson=lesson) == (
        data,
        advice,
    )
    assert db.verify() == checkpoint
    with pytest.raises(ValueError, match="actionable lesson"):
        dream_recall.recall(module, root, checkpoint=checkpoint, lesson="0" * 64)
    db.append("cold.observation", {}, {})
    with pytest.raises(ValueError, match="checkpoint"):
        dream_recall.recall(module, root, checkpoint=checkpoint, lesson=lesson)
    with pytest.raises(ValueError, match="stale"):
        dream_recall.recall(module, root, checkpoint=db.verify(), lesson=lesson)


def test_import_never_confers_permission_even_with_an_updated_checkpoint(tmp_path):
    module, source, _, advice = _journal(tmp_path / "source")
    root = tmp_path / "other"
    db = Memory(root / "experience")
    db.import_file(source.export(tmp_path / "transfer.zip"))
    with pytest.raises(ValueError, match="foreign"):
        dream_recall.recall(
            module, root, checkpoint=db.verify(), lesson=sha(encode(advice))
        )


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"inherited": b"different"}, "predecessor bytes"),
        ({"mislink": True}, "broken study link"),
        ({"authority": True}, "actionable lesson"),
    ],
)
def test_valid_journal_alone_cannot_authorize_changed_study(tmp_path, changes, reason):
    root = tmp_path / "study"
    module, db, _, advice = _journal(root, **changes)
    with pytest.raises(ValueError, match=reason):
        dream_recall.recall(
            module, root, checkpoint=db.verify(), lesson=sha(encode(advice))
        )


def _crash_between_records(path):
    """Force actual dirty-page spill, then die without SQLite cleanup."""
    store = dream_group_record.store
    with store.session(path, write=True) as (conn, origin):
        conn.execute("PRAGMA cache_size=32")
        dream_group_record._insert(
            conn, origin, "unfinished_evidence", {}, {}, [], {"log": b"a" * (4 << 20)}
        )
        os._exit(72)


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="SQLite error names require Python 3.11"
)
def test_real_process_loss_validates_copy_before_touching_live_pair(tmp_path):
    root = tmp_path / "study"
    module, db, data, advice = _journal(root)
    checkpoint = db.verify()
    path = db.root / "experience.sqlite3"
    rollback = db.root / "experience.sqlite3-journal"
    before = path.read_bytes()
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_between_records, args=(db.root,)
    )
    child.start()
    try:
        child.join(timeout=20)
        assert child.exitcode == 72 and rollback.is_file()
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    damaged = path.read_bytes(), rollback.read_bytes()
    assert len(damaged[0]) > len(before)
    with pytest.raises(ValueError) as error:
        db.verify()
    assert error.value.__cause__.sqlite_errorname == "SQLITE_READONLY_ROLLBACK"
    for bad, wrong in (
        (dict(checkpoint, head="0" * 64), sha(before)),
        (checkpoint, "f" * 64),
        (dict(checkpoint, origin="b" * 64), sha(before)),
    ):
        with pytest.raises(ValueError):
            recover_interrupted(db.root, bad, database_sha256=wrong)
        assert (path.read_bytes(), rollback.read_bytes()) == damaged
    altered = bytearray(damaged[1])
    altered[512 + 4 + 200] ^= 1
    rollback.write_bytes(altered)
    with pytest.raises(ValueError):
        recover_interrupted(db.root, checkpoint, database_sha256=sha(before))
    assert (path.read_bytes(), rollback.read_bytes()) == (damaged[0], bytes(altered))
    rollback.write_bytes(damaged[1])
    result = dream_recall.recall(
        module,
        root,
        checkpoint=checkpoint,
        lesson=sha(encode(advice)),
        database_sha256=sha(before),
    )
    assert result == (data, advice)
    assert (
        path.read_bytes() == before
        and db.verify() == checkpoint
        and not rollback.exists()
    )
    assert not recover_interrupted(db.root, checkpoint)


def test_atomic_evidence_and_lesson_and_exact_retry(tmp_path, monkeypatch):
    root = tmp_path / "study"
    prior, db, _, parent = _journal(root)
    state = db.verify()
    data = {"plan": b"old", "new": b"next", "previous": encode(parent) + b"\n"}
    pins = {k: sha(data[k]) for k in ("new", "previous")}
    next_study = SimpleNamespace(
        p=dream_stream,
        NAME="next",
        FROM=prior.NAME,
        prior=prior,
        MODULES=(),
        OTHER={},
        PINS=pins,
        INPUTS=prior.INPUTS,
        PARENT=sha(encode(parent)),
        TRIAL="new",
        PREDECESSOR="previous",
        read=lambda _: data,
        reconcile=lambda raw: raw == data,
    )
    expected = dict(parent, trial=pins["new"], prior=next_study.PARENT)
    next_study.diagnose = lambda ok: expected if ok else {}

    def submit(anchor):
        return dream_group_record.remember(
            next_study, root, None, checkpoint=anchor, lesson=sha(encode(expected))
        )

    real = dream_group_record._insert

    def fault(conn, origin, kind, *args):
        if kind.endswith("_lesson"):
            raise OSError("second insert")
        return real(conn, origin, kind, *args)

    with monkeypatch.context() as patch:
        patch.setattr(dream_group_record, "_insert", fault)
        with pytest.raises(OSError, match="second insert"):
            submit(state)
    assert db.verify() == state
    assert submit(state) == expected
    first = db.verify()
    assert first["entries"] == 6 and submit(state) == expected and db.verify() == first
    with pytest.raises(ValueError, match="stale"):
        submit(dict(state, head="f" * 64))
    db.append("newer", {}, {})
    with pytest.raises(ValueError, match="stale"):
        submit(state)
