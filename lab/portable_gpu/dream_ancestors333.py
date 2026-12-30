"""Restore an explicitly pinned study ancestor without moving the live head.

The caller supplies independent anchors for both ends. Only a key-only
private destination can receive the database. The selected image, all of
its frames and the chain of compact receipts are required. No descendant
database pages are needed for historical replay. This never updates any
model, deployment decision, authorization or current-state pointer.
"""

import os
import tempfile
from pathlib import Path

from . import dream_spans315 as frames

s = frames.store
need = frames._need
MAX_HOPS = 512


def _trail(vault, key, *, tip, current, ancestor, expected):
    need(
        frames._digest(tip) and frames._digest(ancestor) and tip != ancestor,
        "distinct pinned receipts required",
    )
    path = []
    seal = tip
    child = None
    for _ in range(MAX_HOPS + 1):
        need(frames._digest(seal) and seal not in path, "broken ancestry")
        data = frames._receipt(vault, key, seal)
        journal = data["journal"]
        need(
            set(journal) == {"version", "origin", "head", "entries", "artifacts"}
            and journal["version"] == s.VERSION
            and frames._digest(journal["head"])
            and type(journal["entries"]) is int
            and journal["entries"] > 0
            and type(journal["artifacts"]) is int
            and journal["artifacts"] >= 0,
            "invalid study identity",
        )
        if child is None:
            frames._matches(journal, current)
        else:
            need(
                journal["entries"] < child["entries"]
                and journal["artifacts"] <= child["artifacts"],
                "non-growing history",
            )
        path.append(seal)
        if seal == ancestor:
            frames._matches(journal, expected)
            return data, path
        seal = data["previous"]
        child = journal
    raise ValueError("study history exceeds recovery bound")


def recover_offline(destination, archive, *, tip, current, ancestor, expected):
    """Audit the receipt chain and restore one earlier generation to an empty study."""
    with frames._exclusive(destination, archive) as (
        root,
        vault,
        _,
        directory,
        key,
        head,
    ):
        need(head == tip, "superseded study receipt")
        need(
            frames._private(root / s.KEY).st_size == 32
            and set(os.listdir(directory)) == {s.KEY},
            "expected key-only destination",
        )
        data, path = _trail(
            vault,
            key,
            tip=tip,
            current=current,
            ancestor=ancestor,
            expected=expected,
        )
        target = root / s.DB
        with tempfile.TemporaryDirectory(dir=root) as folder:
            temp = Path(folder)
            staged = temp / s.DB
            with staged.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                frames._stream(vault, data, f.write)
                f.flush()
                os.fsync(f.fileno())
            with s.database(staged, s.sha(key), False) as db:
                frames._matches(s.check(db, s.sha(key)), expected)
            need(
                frames._read(vault / "HEAD", 64) == tip.encode("ascii")
                and s.key_bytes(root) == key
                and set(os.listdir(directory)) == {s.KEY, temp.name}
                and not os.path.lexists(target),
                "state changed during recovery",
            )
            os.replace(staged, target)
            os.fsync(directory)
        return {
            "hops": len(path) - 1,
            "trail": s.sha(s.encode(path)),
            "image": data["image"],
            "entries": expected["entries"],
            "offline": True,
            "adopt": False,
        }
