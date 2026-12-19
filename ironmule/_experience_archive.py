"""Data-only exchange and journal-specific, authenticated recovery snapshots."""

from __future__ import annotations

import hmac
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from ._experience_store import (
    DB,
    DIGEST,
    KEY,
    VERSION,
    _link,
    _regular,
    _valid,
    blob,
    check,
    database,
    decode,
    encode,
    initialize,
    key_bytes,
    locked,
    put,
    scan,
    session,
    sha,
)


@contextmanager
def _publish(path):
    """Publish a complete private file, even if writing or syncing fails."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _regular(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "archive"
        with tmp.open("xb") as output:
            os.fchmod(output.fileno(), 0o600)
            yield output
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _signature(raw, key):
    # An export has a checksum, not a claim of authorship.
    return sha(raw).encode() if key is None else hmac.digest(key, raw, "sha256").hex().encode()


def _branch(rows, tip, origin):
    """Project a portable journal onto the exact dependency closure of one local event."""
    if not _valid(tip, DIGEST):
        raise ValueError("invalid export tip")
    missing, selected, refs = {tip}, [], set()
    for row in reversed(rows):
        if row["id"] not in missing:
            continue
        if row["imported"]:
            raise ValueError("imported entry in local export branch")
        missing.remove(row["id"])
        missing.update(row["dependencies"])
        refs.update(row["artifacts"].values())
        selected.append(row)
    if missing:
        raise ValueError("incomplete local export branch")
    selected.reverse()
    head = ""
    for row in selected:
        head = _link(head, row["id"], False)
    journal = {"version": VERSION, "origin": origin, "head": head, "entries": len(selected), "artifacts": len(refs)}
    return journal, selected, sorted(refs)


def save(root, path, *, backup, tip=None):
    if backup and tip is not None:
        raise ValueError("a backup must contain the entire journal")
    if path.parent.resolve() == root.resolve() and path.name in {DB, KEY, DB + "-journal", DB + "-wal", DB + "-shm"}:
        raise ValueError("reserved journal path")
    with session(root) as (db, origin):
        key = key_bytes(root) if backup else None
        journal = check(db, origin)
        rows = scan(db, origin)
        if tip is None:
            digests = (r[0] for r in db.execute("SELECT digest FROM blobs ORDER BY digest"))
        else:
            journal, rows, digests = _branch(rows, tip, origin)
        raw = encode({"version": VERSION, "backup": backup, "journal": journal, "entries": rows})
        with _publish(path) as output, ZipFile(output, "w") as archive:
            # Branch exports must be byte-identical when re-created after a crash.
            def write(name, data):
                archive.writestr(ZipInfo(name) if tip is not None else name, data)

            write("manifest.json", raw)
            write("checksum", _signature(raw, key))
            for digest in digests:
                write("blobs/" + digest, blob(db, digest))
    return path


def _records(archive, key):
    names = archive.namelist()
    if (len(names) != len(set(names)) or not {"manifest.json", "checksum"}.issubset(names)
            or any(i.compress_type != ZIP_STORED or i.compress_size != i.file_size
                   or i.file_size > 1_000_000_000 or i.flag_bits & 1 for i in archive.infolist())):
        raise ValueError("invalid journal archive")
    raw = archive.read("manifest.json")
    if not hmac.compare_digest(archive.read("checksum"), _signature(raw, key)):
        raise ValueError("damaged archive or wrong journal key")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or set(manifest) != {"version", "journal", "backup", "entries"}
            or type(manifest["version"]) is not int or manifest["version"] != VERSION
            or manifest["backup"] is not (key is not None) or not isinstance(manifest["entries"], list)
            or not isinstance(manifest["journal"], dict) or encode(manifest) != raw):
        raise ValueError("invalid journal manifest")
    journal = manifest["journal"]
    if (set(journal) != {"version", "origin", "head", "entries", "artifacts"}
            or not _valid(journal["origin"], DIGEST)
            or any(type(journal[field]) is not int for field in ("version", "entries", "artifacts"))):
        raise ValueError("invalid archive journal identity")
    known, refs, records, head = set(), set(), [], ""
    for entry in manifest["entries"]:
        if type(entry) is not dict:
            raise ValueError("invalid journal record")
        record_id, imported = entry.pop("id", None), entry.pop("imported", None)
        raw = encode(entry)
        record = decode(raw)
        if (type(imported) is not bool or record_id != sha(raw) or record_id in known
                or not imported and record["origin"] != journal["origin"]
                or not known.issuperset(record["dependencies"])):
            raise ValueError("unverified experience or dependencies")
        known.add(record_id)
        refs.update(record["artifacts"].values())
        head = _link(head, record_id, imported)
        records.append((raw, imported))
    if set(names) != {"manifest.json", "checksum", *("blobs/" + d for d in refs)}:
        raise ValueError("unmatched archive content")
    if (journal.get("head") != head or journal.get("entries") != len(records)
            or journal.get("artifacts") != len(refs) or journal.get("version") != VERSION):
        raise ValueError("inconsistent archive counts")
    return journal, records, refs


def _load(path, db, origin, key=None):
    _regular(path)
    before = db.execute("SELECT count(*) FROM records").fetchone()[0]
    try:
        # No ZIP member is extracted, imported as Python, or loaded as a library.
        with ZipFile(path) as archive:
            journal, records, refs = _records(archive, key)
            for digest in refs:
                data = archive.read("blobs/" + digest)
                if sha(data) != digest:
                    raise ValueError("damaged archived artifact")
                db.execute("INSERT OR IGNORE INTO blobs VALUES (?,?)", (digest, data))
            for raw, imported in records:
                put(db, raw, {}, imported=key is None or imported)
    except (BadZipFile, NotImplementedError, RecursionError) as exc:
        raise ValueError("unreadable experience archive") from exc
    verified = check(db, origin)
    if key is not None and verified != journal:
        raise ValueError("backup for a different journal")
    return verified["entries"] - before


def merge(root, path):
    with session(root, write=True) as (db, origin):
        return _load(path, db, origin)


def restore(root, path):
    # A broken database need not be opened. Only a backup signed by the
    # original local key may preserve local provenance.
    with locked(root) as directory, tempfile.TemporaryDirectory(dir=root) as folder:
        key = key_bytes(root)
        origin = sha(key)
        staged = Path(folder) / DB
        initialize(staged, origin)
        os.chmod(staged, 0o600)
        with database(staged, origin, True) as db:
            _load(path, db, origin, key)
        for suffix in ("-journal", "-wal", "-shm"):
            (root / (DB + suffix)).unlink(missing_ok=True)
        os.replace(staged, root / DB)
        os.fsync(directory)
