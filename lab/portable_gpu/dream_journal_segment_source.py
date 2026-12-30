"""Read the last two advisory lab studies from a sealed private journal.

A continuation is a new bounded journal, never a new service authority.
The entire previous image must be preserved. Only pinned cold experiment
pairs can be re-materialized, after both studies replay locally.
"""

import hashlib
import os
from contextlib import contextmanager

from ironmule import _experience_store as store

from . import dream_recall as replay
from . import dream_spans315 as snapshots
from . import dream_stream
from .dream_match import need

DENY = dream_stream.plan.DENY
sha = store.sha
encode = store.encode
BRIDGE = "cold.segment_boundary"
CARRY_LIMIT = snapshots.VOLUME


def file_identity(path):
    before = snapshots._private(path)
    with path.open("rb") as f:
        need(os.path.samestat(before, os.fstat(f.fileno())), "changed journal file")
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    after = snapshots._private(path)
    need(
        os.path.samestat(before, after)
        and before.st_size == after.st_size
        and before.st_ctime_ns == after.st_ctime_ns
        and before.st_mtime_ns == after.st_mtime_ns,
        "changed journal file",
    )
    return digest


class Local:
    """Read from the already locked, verified SQLite snapshot."""

    def __init__(self, conn, rows):
        self.conn = conn
        self.rows = {row["id"]: row for row in rows}
        self.cache = {}
        self.size = 0

    def read_artifacts(self, record, names):
        need(
            record in self.rows
            and not self.rows[record]["imported"]
            and len(names) == len(set(names)),
            "not a local study",
        )
        result = {}
        for name in names:
            digest = self.rows[record]["artifacts"][name]
            if digest not in self.cache:
                length = self.conn.execute(
                    "SELECT length(data) FROM blobs WHERE digest=?", (digest,)
                ).fetchone()
                need(
                    length and 0 <= length[0] <= CARRY_LIMIT - self.size,
                    "continuation input limit",
                )
                data = store.blob(self.conn, digest)
                self.size += len(data)
                need(self.size <= CARRY_LIMIT, "continuation input limit")
                self.cache[digest] = data
            result[name] = self.cache[digest]
        return result


def metadata(study, records, checkpoint, seal, image, lesson):
    need(
        len(records) >= 6
        and study.p is dream_stream
        and study.prior.p is dream_stream
        and study.FROM == study.prior.NAME
        and study.FROM != study.NAME
        and snapshots._digest(lesson)
        and snapshots._digest(seal)
        and snapshots._digest(image),
        "missing source studies",
    )
    source = records[-4:]
    for row in source:
        need(
            not row["imported"]
            and row["origin"] == checkpoint["origin"]
            and all(row["payload"].get(k) is False for k in DENY),
            "non-local or actionable row",
        )
    for tip in source[1::2]:
        body = tip["payload"]
        need(
            body.get("advisory_only") is True
            and body.get("measurement_qualified") is False
            and body.get("next") == "pause"
            and type(body.get("max_proposals")) is int
            and body["max_proposals"] == 0
            and not tip["artifacts"]
            and not body.get("production_training_labels", 0)
            and not body.get("device_execution", False),
            "non-advisory input",
        )
    need(
        sha(encode(source[-1]["payload"])) == lesson
        and sha(encode(source[1]["payload"])) == study.PARENT,
        "unexpected prior lessons",
    )
    return dict(
        schema="ironmule.advisory-segment/1",
        previous=checkpoint,
        seal=seal,
        image=image,
        ids=[record["id"] for record in source],
        studies=[study.FROM, study.NAME],
        lineage=[record["dependencies"] for record in source],
        tip=lesson,
        prior=study.PARENT,
        advisory_only=True,
        training_labels=0,
        measurement_qualified=False,
        **DENY,
    )


def _settled(root):
    need(
        not any(
            os.path.lexists(root / (store.DB + suffix))
            for suffix in ("-journal", "-wal", "-shm")
        ),
        "unsettled previous journal",
    )


def validate_archive(vault, key, seal):
    try:
        data = snapshots._receipt(vault, key, seal)
        snapshots._stream(vault, data, lambda _: None)
        return data
    except FileNotFoundError as e:
        raise ValueError("incomplete segment archive") from e


@contextmanager
def locked(study, root, vault, *, checkpoint, seal, lesson):
    """Hold the predecessor against concurrent replacement until publication."""
    need(
        root.is_dir()
        and vault.is_dir()
        and (root / store.KEY).is_file()
        and (root / store.DB).is_file(),
        "missing previous segment",
    )
    with snapshots._exclusive(root, vault) as (origin, archive, _, _, key, head):
        need(snapshots._digest(seal) and head == seal, "superseded segment")
        data = validate_archive(archive, key, seal)
        snapshots._matches(data["journal"], checkpoint)
        _settled(origin)
        source = origin / store.DB
        need(
            source.resolve(strict=True) == source
            and snapshots._private(source).st_size == data["bytes"]
            and file_identity(source) == data["image"],
            "unsealed source image",
        )
        with store.database(source, sha(key), False) as conn:
            snapshots._matches(store.check(conn, sha(key)), checkpoint)
            rows = store.scan(conn, sha(key))
            anchor = metadata(study, rows, checkpoint, seal, data["image"], lesson)
            view = Local(conn, rows)
            replay._prove(view, study.prior, rows[:-2], study.PARENT)
            replay._prove(view, study, rows, lesson)
            source_rows = rows[-4:]
            need(
                {v for r in source_rows for v in r["artifacts"].values()}
                == view.cache.keys(),
                "mismatched evidence set",
            )
            yield anchor, source_rows, view.cache
            _settled(origin)
            need(
                file_identity(source) == data["image"]
                and snapshots._read(archive / "HEAD", 64) == seal.encode(),
                "changed prior checkpoint",
            )
