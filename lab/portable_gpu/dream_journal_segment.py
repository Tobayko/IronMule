"""Begin an explicitly linked, bounded segment for offline research.

One independent source seal and two locally replayed study pairs are
required. The previous checkpoint is never replaced. Newly materialized
records preserve the evidence bytes, decisions and original links in the
boundary. They yield no new observations, training labels or authority.
"""

import hmac
import json
import os
import tempfile
from pathlib import Path

from . import dream_group_record as paired
from . import dream_journal_segment_source as source
from .dream_match import need

snap = source.snapshots
store = source.store
encode = store.encode
sha = store.sha
FILE = "continuation.json"


def _private(path):
    meta = path.lstat()
    need(
        path.resolve(strict=True) == path
        and path.is_dir()
        and meta.st_uid == os.geteuid()
        and not meta.st_mode & 0o077,
        "untrusted segment directory",
    )


def _scope():
    return source.dream_stream.scope(
        "journal_segment",
        "journal_segment_source",
        "group_record",
        "recall",
        "spans315",
    )


def _records(origin, boundary, records):
    """Produce canonical bodies. Never carry the previous key to the new store."""
    need(
        len(records) == 4 and origin != boundary["previous"]["origin"],
        "aliased journal",
    )
    anchor = store.body(origin, source.BRIDGE, _scope(), boundary, {}, [])
    bodies = [anchor]
    ids = [sha(encode(anchor))]
    for record, links in zip(records, ([0], [1, 0], [2, 1], [3, 2, 1]), strict=True):
        body = store.body(
            origin,
            record["kind"],
            record["scope"],
            record["payload"],
            record["artifacts"],
            [ids[i] for i in links],
        )
        bodies.append(body)
        ids.append(sha(encode(body)))
    need(len(set(ids)) == 5 and set(ids).isdisjoint(boundary["ids"]), "aliased segment")
    return bodies


def _match(rows, derived):
    expected = [row | {"id": sha(encode(row)), "imported": False} for row in derived]
    need(encode(rows) == encode(expected), "unknown or incomplete continuation")


def _store(folder, boundary, records, artifacts):
    root = folder / "experience"
    root.mkdir(mode=0o700)
    with store.session(root, write=True) as (db, origin):
        need(not store.scan(db, origin), "occupied continuation")
        bodies = _records(origin, boundary, records)
        for obj in bodies:
            key = paired._insert(
                db,
                origin,
                obj["kind"].removeprefix("cold."),
                obj["scope"],
                obj["payload"],
                obj["dependencies"],
                {name: artifacts[v] for name, v in obj["artifacts"].items()},
            )
            need(key == sha(encode(obj)), "unexpected record identity")
        _match(store.scan(db, origin), bodies)
        checkpoint = store.check(db, origin)
    need(
        snap._private(root / store.DB).st_size <= snap.VOLUME,
        "segment seed exceeds one volume",
    )
    return checkpoint


def _snapshot(folder, checkpoint, anchor):
    root = folder / "experience"
    vault = folder / "vault"
    vault.mkdir(mode=0o700)
    seal = snap.checkpoint(root, vault, previous=None, expected=checkpoint)
    proof = {
        "schema": "ironmule.advisory-continuation/1",
        "boundary": sha(encode(anchor)),
        "previous": anchor["seal"],
        "tip": anchor["tip"],
        "checkpoint": checkpoint,
        "image": source.file_identity(root / store.DB),
        "seal": seal,
        "service": False,
        "new_observations": 0,
        "training_labels": 0,
        **source.DENY,
    }
    with (folder / FILE).open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(encode(proof) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    return proof


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _verify(study, folder, anchor, records, expected):
    _private(folder)
    need(snap._digest(expected), "missing continuation witness")
    raw = snap._read(folder / FILE, 1 << 16)
    need(sha(raw) == expected, "unwitnessed continuation")
    root = folder / "experience"
    vault = folder / "vault"
    _private(root)
    _private(vault)
    need(
        (root / store.KEY).is_file() and (root / store.DB).is_file(),
        "incomplete continuation",
    )
    with snap._exclusive(root, vault) as (_, _, _, _, key, seal):
        need(
            snap._digest(seal) and json.loads(raw)["seal"] == seal,
            "unpublished or changed segment",
        )
        data = source.validate_archive(vault, key, seal)
        source._settled(root)
        need(
            data["previous"] is None
            and data["bytes"] <= snap.VOLUME
            and data["image"] == source.file_identity(root / store.DB),
            "unsealed continuation",
        )
        with store.database(root / store.DB, sha(key), False) as conn:
            checkpoint = store.check(conn, sha(key))
            snap._matches(checkpoint, data["journal"])
            rows = store.scan(conn, sha(key))
            _match(rows, _records(sha(key), anchor, records))
            view = source.Local(conn, rows)
            source.replay._prove(view, study, rows, anchor["tip"])
            proof = {
                "schema": "ironmule.advisory-continuation/1",
                "boundary": sha(encode(anchor)),
                "previous": anchor["seal"],
                "tip": anchor["tip"],
                "checkpoint": checkpoint,
                "image": data["image"],
                "seal": seal,
                "service": False,
                "new_observations": 0,
                "training_labels": 0,
                **source.DENY,
            }
            need(raw == encode(proof) + b"\n", "changed segment handoff")
    return proof


def destination(vault, seal):
    need(snap._digest(seal), "missing predecessor seal")
    return Path(vault).absolute().with_name("segment-" + seal)


def _prepare(study, folder, anchor, rows, blobs):
    _private(folder)
    need(not any(folder.iterdir()), "occupied segment")
    checkpoint = _store(folder, anchor, rows, blobs)
    receipt = _snapshot(folder, checkpoint, anchor)
    _sync(folder)
    digest = sha(encode(receipt) + b"\n")
    need(
        receipt == _verify(study, folder, anchor, rows, digest), "continuation changed"
    )
    return digest


def _authentication(root, anchor, digest):
    need(snap._digest(digest), "unsigned segment identity")
    key = store.key_bytes(root)
    need(sha(key) == anchor["previous"]["origin"], "parent key changed")
    payload = encode([anchor["seal"], anchor["previous"]["head"], digest])
    return hmac.digest(key, b"ironmule.advisory-continuation/v1\0" + payload, "sha256")


def _approve(root, folder, anchor, digest):
    with (folder / "origin.mac").open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(_authentication(root, anchor, digest))
        f.flush()
        os.fsync(f.fileno())
    _sync(folder)


def _signed(root, folder, anchor):
    _private(folder)
    digest = sha(snap._read(folder / FILE, 1 << 16))
    stored = snap._read(folder / "origin.mac", 32)
    need(
        hmac.compare_digest(stored, _authentication(root, anchor, digest)),
        "invalid origin seal",
    )
    return digest


def start(study, root, vault, *, checkpoint, seal, lesson):
    """Publish exactly once. Keep the returned digest with the old witness.

    This seeds an advisory successor. The caller must explicitly verify
    the receipt before choosing a new working directory. No pointer
    change or automatic migration of any runtime state is performed.
    """
    target = destination(vault, seal)
    parent = target.parent
    _private(parent)
    with source.locked(
        study, root, vault, checkpoint=checkpoint, seal=seal, lesson=lesson
    ) as (anchor, rows, blobs):
        need(
            target != root
            and root not in target.parents
            and target not in root.parents,
            "invalid destination",
        )
        if os.path.lexists(target):
            # A crash can publish the directory before its acknowledgement.
            # Accept only the exact, parent-authenticated, still dormant seed.
            digest = _signed(root, target, anchor)
            _verify(study, target, anchor, rows, digest)
            _sync(parent)
            return digest
        with tempfile.TemporaryDirectory(prefix=".pending-study-", dir=parent) as tmp:
            candidate = Path(tmp) / "candidate"
            candidate.mkdir(mode=0o700)
            digest = _prepare(study, candidate, anchor, rows, blobs)
            _approve(root, candidate, anchor, digest)
            need(
                _signed(root, candidate, anchor) == digest
                and not os.path.lexists(target),
                "concurrent continuation",
            )
            os.rename(candidate, target)
            _sync(parent)
    return digest


def verify(study, root, vault, *, checkpoint, seal, lesson, expected):
    """Verify both ends before opening a seed. Use an externally retained digest."""
    target = destination(vault, seal)
    _private(target.parent)
    with source.locked(
        study, root, vault, checkpoint=checkpoint, seal=seal, lesson=lesson
    ) as (anchor, rows, _):
        need(_signed(root, target, anchor) == expected, "unwitnessed successor")
        return _verify(study, target, anchor, rows, expected)
