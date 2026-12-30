"""Synthetic rotating lab histories, with real local sealing and crash points."""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_journal_segment as segment

snap = segment.snap
store = snap.store
ops = segment.source.dream_stream


def study(previous, tip, i):
    evidence = f"e{i}"
    k = f"test{i}"
    link = f"input{i}"
    earlier = {f"e{i - 1}": b"example" + bytes([i - 1])} if i else {}
    new = {evidence: b"example" + bytes([i]), link: store.encode(tip) + b"\n"}
    pins = {name: store.sha(v) for name, v in new.items()}
    inputs = {k: store.sha(v) for k, v in earlier.items()}
    module = SimpleNamespace(
        NAME=k,
        FROM=previous.NAME,
        prior=previous,
        p=ops,
        MODULES=(),
        OTHER={},
        TRIAL=evidence,
        PREDECESSOR=link,
        PARENT=store.sha(store.encode(tip)),
        PINS=pins,
        INPUTS=inputs,
    )
    advice = dict(
        ops.plan.DENY,
        identity=store.sha(store.encode(inputs)),
        prior=module.PARENT,
        trial=pins[evidence],
        advisory_only=True,
        measurement_qualified=False,
        next="pause",
        max_proposals=0,
    )
    files = new | earlier
    module.reconcile = lambda raw: raw == files
    module.diagnose = lambda ok: advice if ok else {}
    return module, files, advice


def create(tmp):
    vault = tmp / "vault"
    vault.mkdir(mode=0o700)
    db = Memory(tmp / "original" / "experience")
    actions = SimpleNamespace(NAME="empty")
    tip = {}
    links = []
    for i in range(3):
        actions, files, tip = study(actions, tip, i)
        payload = dict(ops.plan.DENY, pins=actions.PINS, inputs=actions.INPUTS)
        proof = db.append(
            "cold." + actions.NAME + "_evidence",
            ops.scope(),
            payload,
            dependencies=links,
            artifacts=files,
        )
        result = db.append(
            "cold." + actions.NAME + "_lesson",
            ops.scope(),
            tip,
            dependencies=[proof, *links],
        )
        links = [result, proof]
    checkpoint = db.verify()
    seal = snap.checkpoint(db.root, vault, previous=None, expected=checkpoint)
    args = {
        "study": actions,
        "root": db.root,
        "vault": vault,
        "checkpoint": checkpoint,
        "seal": seal,
        "lesson": store.sha(store.encode(tip)),
    }
    return db, segment.destination(vault, seal), args


def test_sealed_history_rolls_once_keeps_old_links_and_supports_next_local_append(
    tmp_path,
):
    db, area, args = create(tmp_path)
    before = list(db.entries())
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: segment.start(**args), range(2))
    assert a == b
    result = segment.verify(**args, expected=a)
    assert result["checkpoint"]["entries"] == 5 and result["new_observations"] == 0
    assert result["checkpoint"]["origin"] != args["checkpoint"]["origin"]
    assert db.verify() == args["checkpoint"] and list(db.entries()) == before
    actual = Memory(area / "experience")
    entries = list(actual.entries())
    boundary = entries[0]["payload"]
    assert boundary["ids"] == [r["id"] for r in before[-4:]]
    assert boundary["lineage"] == [r["dependencies"] for r in before[-4:]]
    assert (
        boundary["previous"] == args["checkpoint"] and boundary["seal"] == args["seal"]
    )
    for row, prior in zip(entries[1:], before[-4:], strict=True):
        assert row["id"] != prior["id"] and all(
            row[k] == prior[k] for k in ("kind", "artifacts", "scope", "payload")
        )
        assert not any(row["payload"][k] for k in ops.plan.DENY)
    restored = tmp_path / "active" / "experience"
    restored.mkdir(mode=0o700, parents=True)
    shutil.copy(actual.root / store.KEY, restored / store.KEY)
    snap.recover(
        restored, area / "vault", seal=result["seal"], expected=result["checkpoint"]
    )
    live = Memory(restored)
    module, files, answer = study(args["study"], entries[-1]["payload"], 3)
    module.read = lambda _: files
    tip = store.sha(store.encode(answer))
    for _ in range(2):
        assert (
            segment.paired.remember(
                module,
                restored.parent,
                None,
                checkpoint=result["checkpoint"],
                lesson=tip,
            )
            == answer
        )
    assert live.verify()["entries"] == 7 and list(live.entries())[:5] == entries
    assert list(db.entries()) == before


def test_lost_acknowledgement_and_partial_publish_preserve_parent(
    tmp_path, monkeypatch
):
    original, target, args = create(tmp_path)
    rename = os.rename
    for done in (False, True):

        def stop(src, dst, *, actual=done):
            assert dst == target
            if actual:
                rename(src, dst)
            raise OSError("interrupted publication")

        with monkeypatch.context() as terms:
            terms.setattr(os, "rename", stop)
            with pytest.raises(OSError, match="interrupted publication"):
                segment.start(**args)
        assert target.exists() is done
        assert original.verify() == args["checkpoint"]
        assert not list(tmp_path.glob(".pending-study-*"))
    former = store.sha((target / segment.FILE).read_bytes())
    assert segment.start(**args) == former
    assert segment.verify(**args, expected=former)["previous"] == args["seal"]


def test_bad_provenance_cannot_be_repaired_by_publishing_again(tmp_path):
    db, area, args = create(tmp_path)
    seal = segment.start(**args)
    assert json.loads((area / segment.FILE).read_bytes())["tip"] == args["lesson"]
    with pytest.raises(ValueError):
        segment.verify(**args, expected="0" * 64)
    for path in (
        area / segment.FILE,
        area / "origin.mac",
        area / "experience" / store.DB,
        area / "vault" / "HEAD",
        args["vault"] / args["seal"],
    ):
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        for check in (segment.start, lambda **kw: segment.verify(**kw, expected=seal)):
            with pytest.raises(ValueError):
                check(**args)
        assert path.read_bytes() != raw
        path.write_bytes(raw)
    assert segment.start(**args) == seal
    db.append("extra", {}, {"event": 1})
    with pytest.raises(ValueError, match="unsealed"):
        segment.verify(**args, expected=seal)


def test_wrong_origin_reordered_copy_or_changed_parent_cannot_open_a_segment(tmp_path):
    db, target, args = create(tmp_path)
    for field in ("lesson", "seal"):
        with pytest.raises(ValueError):
            segment.start(**(args | {field: "0" * 64}))
    bad = Memory(tmp_path / "foreign" / "experience")
    bad.import_file(db.export(tmp_path / "transfer.zip"))
    vault = tmp_path / "other"
    vault.mkdir(mode=0o700)
    seal = snap.checkpoint(bad.root, vault, previous=None, expected=bad.verify())
    with pytest.raises(ValueError, match="non-local"):
        segment.start(
            **(
                args
                | {
                    "root": bad.root,
                    "vault": vault,
                    "checkpoint": bad.verify(),
                    "seal": seal,
                }
            )
        )
    assert not target.exists() and not segment.destination(vault, seal).exists()
