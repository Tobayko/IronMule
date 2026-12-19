"""Content-addressed observations, ordered by a checked SQLite transaction log."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

VERSION = 1
DB = "experience.sqlite3"
KEY = "experience.key"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}")
DIGEST = re.compile("[a-f0-9]{64}")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encode(obj) -> bytes:
    """Reject lossy key coercion, nonfinite numbers and malformed Unicode."""
    def validate(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError("expected string keys")
                validate(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                validate(v)

    try:
        validate(obj)
        return json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid experience JSON") from exc


def _valid(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value)


def body(origin, kind, scope, payload, artifacts, dependencies):
    if (not _valid(origin, DIGEST) or not isinstance(kind, str) or not kind.strip()
            or not isinstance(scope, dict) or not isinstance(payload, dict)
            or not isinstance(artifacts, dict)
            or any(not _valid(k, NAME) or not _valid(v, DIGEST) for k, v in artifacts.items())
            or not isinstance(dependencies, list) or any(not _valid(v, DIGEST) for v in dependencies)
            or len(set(dependencies)) != len(dependencies)):
        raise ValueError("invalid experience record")
    return {"version": VERSION, "origin": origin, "kind": kind, "scope": scope, "payload": payload,
                "artifacts": artifacts, "dependencies": dependencies}


def decode(raw):
    try:
        obj = json.loads(raw)
        if type(obj) is not dict or obj.pop("version") != VERSION:
            raise ValueError("unsupported experience version")
        record = body(**obj)
        if encode(record) != raw:
            raise ValueError("noncanonical experience")
        return record
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("invalid experience JSON") from exc


def _link(prior, record_id, imported):
    return sha(encode([VERSION, prior, record_id, imported]))


def _head(db):
    row = db.execute("SELECT chain FROM records ORDER BY seq DESC LIMIT 1").fetchone()
    expected = db.execute("SELECT head FROM journal").fetchone()
    if expected is None or (row or ("",)) != expected:
        raise ValueError("incomplete experience chain")
    return expected[0]


def blob(db, digest):
    row = db.execute("SELECT data FROM blobs WHERE digest=?", (digest,)).fetchone()
    if row is None or not isinstance(row[0], bytes) or sha(row[0]) != digest:
        raise ValueError("missing or damaged experience artifact")
    return row[0]


def put(db, raw, data, *, imported):
    record = decode(raw)
    record_id = sha(raw)
    if any(db.execute("SELECT 1 FROM records WHERE id=?", (key,)).fetchone() is None
           for key in record["dependencies"]):
        raise ValueError("missing experience dependency")
    for digest in set(record["artifacts"].values()):
        if digest in data:
            if sha(data[digest]) != digest:
                raise ValueError("different experience artifact")
            db.execute("INSERT OR IGNORE INTO blobs VALUES (?,?)", (digest, data[digest]))
        blob(db, digest)
    prior = _head(db)
    exists = db.execute("SELECT body FROM records WHERE id=?", (record_id,)).fetchone()
    if exists:
        if exists[0] != raw:
            raise ValueError("different experience body")
        return record_id
    chain = _link(prior, record_id, imported)
    db.execute("INSERT INTO records(id,body,imported,chain) VALUES (?,?,?,?)",
               (record_id, raw, int(imported), chain))
    db.execute("UPDATE journal SET head=?", (chain,))
    return record_id


def scan(db, origin):
    rows, seen, prior = [], set(), ""
    for seq, key, raw, imported, chain in db.execute("SELECT * FROM records ORDER BY seq"):
        if (seq != len(rows) + 1 or not isinstance(raw, bytes) or sha(raw) != key
                or imported not in (0, 1) or _link(prior, key, bool(imported)) != chain):
            raise ValueError("damaged experience chain")
        record = decode(raw)
        if not imported and record["origin"] != origin:
            raise ValueError("foreign experience marked local")
        if not seen.issuperset(record["dependencies"]):
            raise ValueError("missing or misordered experience dependency")
        seen.add(key)
        rows.append(dict(record, id=key, imported=bool(imported)))
        prior = chain
    if _head(db) != prior:
        raise ValueError("damaged journal head")
    return rows


def check(db, origin):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("damaged experience database")
    records = scan(db, origin)
    refs = {digest for r in records for digest in r["artifacts"].values()}
    if len(refs) != db.execute("SELECT count(*) FROM blobs").fetchone()[0]:
        raise ValueError("unmatched experience artifacts")
    for digest in refs:
        blob(db, digest)
    return {"version": VERSION, "origin": origin, "head": _head(db), "entries": len(records), "artifacts": len(refs)}


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe journal file")


@contextmanager
def locked(root: Path):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("experience directory must be private")
        fcntl.flock(fd, fcntl.LOCK_EX)
        for name in (KEY, DB, DB + "-journal", DB + "-wal", DB + "-shm"):
            _regular(root / name)
        yield fd
    finally:
        os.close(fd)


def key_bytes(root):
    with (root / KEY).open("rb") as source:
        info = os.fstat(source.fileno())
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("experience key must be private")
        key = source.read(33)
    if len(key) != 32:
        raise ValueError("invalid journal key")
    return key


def initialize(path, origin):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE journal(version INTEGER, origin TEXT, head TEXT);
            CREATE TABLE records(seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,
                                 body BLOB NOT NULL, imported INTEGER NOT NULL, chain TEXT NOT NULL);
            CREATE TABLE blobs(digest TEXT PRIMARY KEY, data BLOB NOT NULL);
        """)
        db.execute("INSERT INTO journal VALUES (?,?,?)", (VERSION, origin, ""))
        db.commit()


@contextmanager
def database(path, origin, write):
    try:
        mode = "rw" if write else "ro"
        with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, isolation_level=None)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if db.execute("SELECT version,origin FROM journal").fetchall() != [(VERSION, origin)]:
                raise ValueError("unrecognized journal identity or version")
            _head(db)
            yield db
            db.commit()
    except sqlite3.Error as exc:
        raise ValueError("cannot read or commit experience journal") from exc


@contextmanager
def session(root, *, write=False):
    with locked(root) as directory:
        path = root / DB
        if not path.exists() and not (root / KEY).exists():
            key = os.urandom(32)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp)
                with (temp / KEY).open("xb") as out:
                    out.write(key)
                    out.flush()
                    os.fsync(out.fileno())
                initialize(temp / DB, sha(key))
                for name in (KEY, DB):
                    os.chmod(temp / name, 0o600)
                    os.replace(temp / name, root / name)
                os.fsync(directory)
        if not path.exists() or not (root / KEY).exists():
            raise ValueError("incomplete experience journal")
        origin = sha(key_bytes(root))
        with database(path, origin, write) as db:
            if write:
                check(db, origin)
            yield db, origin
