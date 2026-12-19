"""A local journal of training observations. Reading an entry never activates it."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from ._experience_store import blob, body, check, encode, put, scan, session


def directory(root) -> Path:
    """Resolve the shared experience location for a product state directory."""
    return Path(os.environ.get("IRONMULE_EXPERIENCE_DIR") or Path(root) / "experience").expanduser()


class Memory:
    """Store immutable JSON observations and opaque bytes in a private directory.

    Identical observations in the same journal have the same ID. Supply a run ID
    in the payload to distinguish repetitions. An import never confers local trust.
    """

    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()

    def append(self, kind: str, scope: dict, payload: dict, *,
               artifacts: dict[str, bytes] | None = None, dependencies: Sequence[str] = ()) -> str:
        """Atomically append an observation referencing only earlier observations."""
        if artifacts is None:
            artifacts = {}
        if not isinstance(artifacts, dict) or not all(isinstance(v, bytes) for v in artifacts.values()):
            raise ValueError("expected a mapping of artifact names to bytes")
        if not isinstance(dependencies, Sequence) or isinstance(dependencies, (str, bytes)):
            raise TypeError("expected a sequence of observation IDs")
        names = {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()}
        with session(self.root, write=True) as (db, origin):
            record = body(origin, kind, scope, payload, names, list(dependencies))
            return put(db, encode(record), {names[k]: v for k, v in artifacts.items()}, imported=False)

    def entries(self, *, kind: str | None = None, scope: dict | None = None) -> Iterable[dict]:
        """Return a consistent, oldest-first snapshot. Filters use exact identity."""
        match = None if scope is None else encode(scope)
        with session(self.root) as (db, origin):
            rows = [row for row in scan(db, origin) if (kind is None or row["kind"] == kind)
                    and (match is None or encode(row["scope"]) == match)]
        return iter(rows)

    def read_artifact(self, id: str, name: str) -> bytes:
        """Read a verified blob belonging to this observation, never a filesystem path."""
        with session(self.root) as (db, origin):
            for row in scan(db, origin):
                if row["id"] == id:
                    return blob(db, row["artifacts"][name])
        raise KeyError(id)

    def verify(self) -> dict:
        """Check the database, chain, dependencies and all referenced bytes."""
        with session(self.root) as (db, origin):
            return check(db, origin)

    def export(self, path) -> Path:
        """Write a portable data-only archive, including all referenced blobs."""
        from ._experience_archive import save

        return save(self.root, Path(path), backup=False)

    def import_file(self, path) -> int:
        """Merge a verified archive in one transaction. Return the number of new IDs."""
        from ._experience_archive import merge

        return merge(self.root, Path(path))

    def backup(self, path) -> Path:
        """Write a recovery snapshot authenticated by this journal's private key."""
        from ._experience_archive import save

        return save(self.root, Path(path), backup=True)

    def restore(self, path) -> None:
        """Recover this journal from one of its authenticated backups."""
        from ._experience_archive import restore

        restore(self.root, Path(path))


if __name__ == "__main__":
    from ._experience_cli import main

    raise SystemExit(main())
