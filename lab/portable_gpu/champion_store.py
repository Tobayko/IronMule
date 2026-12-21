"""Authenticated local champion pointer for CUDA generation trials."""
from __future__ import annotations

import hmac
import json
import os
import stat
import tempfile
from dataclasses import asdict, dataclass

from ironmule._experience_store import blob, encode, key_bytes, scan, session, sha

DECISION = "cuda.generation.decision"
_NONPROMOTING = {"veto", "invalid", "error"}


@dataclass(frozen=True)
class State:
    generation: int = 0
    event: str | None = None
    active: str | None = None
    revision: int = 0


def _digest(value):
    return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _token(scope, data, key):
    return hmac.digest(key, encode(["cuda.champion.v1", scope, data]), "sha256").hex()


def _location(memory, base):
    if type(base) is not dict or not base or {"shape", "binary", "generated_sha256"} & base.keys():
        raise ValueError("champion requires a base scope")
    return memory.root / ("champion-" + sha(encode(base)) + ".json")


def _atomic(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staging = os.path.join(temp, "champion.json")
        with open(staging, "xb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(encode(value))
            out.flush()
            os.fsync(out.fileno())
        os.replace(staging, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write(path, scope, state, key):
    data = asdict(state)
    _atomic(path, {"state": data, "tag": _token(scope, data, key)})


def _private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("unsafe champion state file")
        raw = source.read(2049)
    if len(raw) > 2048:
        raise ValueError("oversized champion state")
    return raw


def _read(path, scope, key):
    raw = _private(path)
    try:
        record = json.loads(raw)
        data, tag = record["state"], record["tag"]
        if not _digest(tag) or not hmac.compare_digest(tag, _token(scope, data, key)):
            raise ValueError("champion state authentication failed")
        if type(data) is not dict or set(data) != {"generation", "event", "active", "revision"}:
            raise ValueError("invalid champion state")
        state = State(**data)
        if (type(state.generation) is not int or type(state.revision) is not int
                or not 0 <= state.generation <= state.revision
                or (state.event is None) != (state.revision == 0)
                or (state.active is None) != (state.generation == 0)
                or any(key is not None and not _digest(key) for key in (state.event, state.active))):
            raise ValueError("invalid champion state")
        return state
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("invalid champion state") from exc


def _receipt(path):
    return path.with_suffix(".revision")


def _fingerprint(state):
    return sha(encode(asdict(state)))


def _revision_tag(scope, committed, pending, key):
    return hmac.digest(key, encode(["cuda.champion.revision.v1", scope, committed, pending]), "sha256").hex()


def _record(path, scope, key, state, successor=None):
    committed = _fingerprint(state)
    pending = _fingerprint(successor) if successor is not None else None
    _atomic(_receipt(path), {"committed": committed, "pending": pending,
                             "tag": _revision_tag(scope, committed, pending, key)})


def _confirm(path, base, key, state, rows):
    """Only the atomic pointer swap selects a side of an interrupted transition."""
    try:
        raw = _private(_receipt(path))
    except FileNotFoundError:
        # The only safe bootstrap is an empty scope. Never bless a restored
        # pointer just because its confirmation is missing.
        if state != State() or any(_local(row, base) for row in rows.values()):
            raise ValueError("missing authenticated champion revision") from None
        _record(path, base, key, state)
        return
    try:
        record = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("malformed champion revision") from exc
    if (type(record) is not dict or set(record) != {"committed", "pending", "tag"}
            or not _digest(record["committed"]) or not _digest(record["tag"])
            or record["pending"] is not None and not _digest(record["pending"])
            or encode(record) != raw):
        raise ValueError("invalid champion revision")
    committed, pending = record["committed"], record["pending"]
    if not hmac.compare_digest(record["tag"], _revision_tag(base, committed, pending, key)):
        raise ValueError("champion revision authentication failed")
    if _fingerprint(state) not in (committed, pending):
        raise ValueError("stale champion pointer or revision")
    if pending is not None:
        _record(path, base, key, state)


def _local(row, base):
    return row["kind"] == DECISION and encode(row["scope"]) == encode(base) and not row["imported"]


def _decision(rows, key, base):
    if not _digest(key) or key not in rows or not _local(rows[key], base):
        raise ValueError("champion decision is missing, imported or foreign")
    return rows[key]


def _verify_artifacts(db, rows, *keys):
    seen = set()
    pending = [key for key in keys if key is not None]
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        row = rows[key]
        for digest in row["artifacts"].values():
            blob(db, digest)
        pending.extend(row["dependencies"])


def _load(db, rows, path, base, key):
    try:
        state = _read(path, base, key)
    except FileNotFoundError:
        if os.path.lexists(_receipt(path)) or any(_local(row, base) for row in rows.values()):
            raise ValueError("missing authenticated champion state")
        state = State()
        _write(path, base, state, key)
    if state.event is not None:
        payload = _decision(rows, state.event, base)["payload"]
        status = payload.get("status")
        if (type(status) is not str or status not in _NONPROMOTING | {"passed", "withdrawn"}
                or type(payload.get("generation")) is not int or payload["generation"] != state.generation):
            raise ValueError("decision disagrees with champion state")
        actual = state.event if status == "passed" else payload.get("active")
        if actual != state.active:
            raise ValueError("decision disagrees with active champion")
    if state.active is not None:
        payload = _decision(rows, state.active, base)["payload"]
        if payload.get("status") != "passed" or payload.get("generation") != state.generation:
            raise ValueError("active champion lacks a local promotion")
    _verify_artifacts(db, rows, state.event, state.active)
    _confirm(path, base, key, state, rows)
    return state


def load(memory, base) -> State:
    """Load verified local state, creating a signed origin only for a new scope."""
    from .reduction_session import withdrawn

    path = _location(memory, base)
    with session(memory.root) as (db, origin):
        rows = {row["id"]: row for row in scan(db, origin)}
        state = _load(db, rows, path, base, key_bytes(memory.root))
        if state.active is not None and withdrawn(memory, base, state.active):
            raise ValueError("active champion was withdrawn")
        return state


def _withdrawal_tag(base, state, request, key):
    return _token(base, ["cuda.withdraw.v1", asdict(state), request], key)


def seal_withdrawal(memory, base, state, reason, stamp):
    """A durable veto, with enough authenticated data to retry only this withdrawal."""
    from .reduction_session import _withdrawal, withdrawn

    path = _location(memory, base)
    with session(memory.root) as (db, origin):
        rows = {r["id"]: r for r in scan(db, origin)}
        key = key_bytes(memory.root)
        if (state.active is None or state != _load(db, rows, path, base, key)
                or withdrawn(memory, base, state.active)):
            raise ValueError("stale champion withdrawal")
        request = {"reason": reason, "at_ns": stamp}
        record = {"request": request, "tag": _withdrawal_tag(base, state, request, key)}
        if type(reason) is not str or len(encode(record)) > 2048:
            raise ValueError("invalid withdrawal reason")
        _atomic(memory.root / _withdrawal(base, state.active), record)


def pending_withdrawal(memory, base):
    """A damaged or unbound veto keeps blocking use and grants no transition."""
    from .reduction_session import _withdrawal, withdrawn

    path = _location(memory, base)
    if not os.path.lexists(path):
        return None
    with session(memory.root) as (db, origin):
        key = key_bytes(memory.root)
        state = _read(path, base, key)
        if state.event is None:
            return None
        blocked = state.active is not None and withdrawn(memory, base, state.active)
        if not blocked:
            # The swap may have succeeded just before the process died. Check
            # this hint under the lock, then authenticate it in _load before
            # treating an immediate retry as completion of that rollback.
            receipt = json.loads(_private(_receipt(path)))
            if type(receipt) is not dict or receipt.get("pending") != _fingerprint(state):
                return None
        rows = {r["id"]: r for r in scan(db, origin)}
        if _load(db, rows, path, base, key) != state:
            raise ValueError("stale champion withdrawal")
        if not blocked:
            return (state, None) if rows[state.event]["payload"]["status"] == "withdrawn" else None
        raw = _private(memory.root / _withdrawal(base, state.active))
        record = json.loads(raw)
        request = record.get("request") if type(record) is dict else None
        if (type(request) is not dict or set(request) != {"at_ns", "reason"}
                or type(request["at_ns"]) is not int or type(request["reason"]) is not str
                or not hmac.compare_digest(raw, encode({"request": request,
                                                        "tag": _withdrawal_tag(base, state, request, key)}))):
            raise ValueError("unauthenticated withdrawal")
        return state, request


def commit(memory, base, expected: State, event: str) -> State:
    """Advance the local pointer to an already appended decision using compare-and-swap."""
    from .reduction_session import withdrawn

    path = _location(memory, base)
    with session(memory.root) as (db, origin):
        rows = {row["id"]: row for row in scan(db, origin)}
        key = key_bytes(memory.root)
        prior = _load(db, rows, path, base, key)
        if type(expected) is not State or expected != prior:
            raise ValueError("stale champion state")
        row = _decision(rows, event, base)
        payload = row["payload"]
        dependencies = set(row["dependencies"])
        required = {key for key in (prior.event, prior.active) if key is not None}
        if (event == prior.event or not required <= dependencies or "parent" not in payload
                or payload["parent"] != prior.active):
            raise ValueError("decision does not follow the current champion state")
        status = payload.get("status")
        generation = payload.get("generation")
        if type(generation) is not int or type(status) is not str:
            raise ValueError("invalid champion decision status or generation")
        if status != "withdrawn" and prior.active is not None and withdrawn(memory, base, prior.active):
            raise ValueError("cannot advance a withdrawn champion")
        if status == "passed":
            active = event
            if generation != prior.generation + 1 or "active" in payload or withdrawn(memory, base, event):
                raise ValueError("invalid or withdrawn champion promotion")
        elif status in _NONPROMOTING:
            active = prior.active
            if "active" not in payload or payload["active"] != active or generation != prior.generation:
                raise ValueError("non-promoting decision changes the champion")
        elif status == "withdrawn":
            if prior.active is None or "active" not in payload:
                raise ValueError("withdrawal requires an active champion and an explicit target")
            active = payload["active"]
            if active is not None:
                previous = _decision(rows, active, base)["payload"]
                if (active not in dependencies or active != rows[prior.active]["payload"].get("parent")
                        or previous.get("status") != "passed" or generation != prior.generation - 1
                        or previous.get("generation") != generation or withdrawn(memory, base, active)):
                    raise ValueError("invalid rollback target")
            elif generation != 0:
                raise ValueError("origin rollback must target generation zero")
        else:
            raise ValueError("invalid generation decision status")
        _verify_artifacts(db, rows, event)
        current = State(generation, event, active, prior.revision + 1)
        # The directory lock spans all three durable writes. On restart a
        # prepared receipt permits exactly the old or the new signed pointer.
        _record(path, base, key, prior, current)
        _write(path, base, current, key)
        _record(path, base, key, current)
        return current
