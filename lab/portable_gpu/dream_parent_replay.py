"""Reproduce the G1 diagnostic or extend it with additional verified transfers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_parent as parent
from . import generation_bundle

DATA = Path(__file__).parent / "results" / "rtx-a6000-parent-20261226.json"
DIGEST = "d23aee274de37cb8640bf9d83a58284744281cdeec025ecbd852f07c12ced333"


def load(path=DATA):
    raw = generation_bundle._read(Path(path).absolute(), 1 << 20)
    if sha(raw) != DIGEST:
        raise ValueError("unrecognized G1 observations")
    return json.loads(raw)


def _merge(rows, additions):
    known = {r["observation"]: r for r in rows}
    for r in additions:
        if encode(known.setdefault(r["observation"], r)) != encode(r):
            raise ValueError("conflicting G1 evidence")
    return [known[k] for k in sorted(known)]


def _restore(entry, known):
    deps = [known[i] for i in entry["dependencies"]]
    rows = [d["payload"] for d in deps]
    if any(
        d["kind"] != "parent.observation" or d["scope"] != entry["scope"] for d in deps
    ) or encode(entry["payload"]) != encode(parent.analyze(rows)):
        raise ValueError("parent journal does not reproduce the diagnostic")
    return rows


def replay(*, additional=(), journal=None):
    rows = _merge(load(), (parent.observe(path, pin) for path, pin in additional))
    if journal is None:
        return parent.analyze(rows)
    memory = Memory(journal)
    memory.verify()
    scope = {"version": parent.VERSION, "cohort": rows[0]["cohort"]}

    def local_records():
        return {e["id"]: e for e in memory.entries(scope=scope) if not e["imported"]}

    # Only complete, reproducible local analyses extend the pinned history.
    known = local_records()
    for entry in known.values():
        if entry["kind"] == "parent.analysis":
            rows = _merge(rows, _restore(entry, known))
    result = parent.remember(memory, rows)
    known = local_records()
    if encode(_restore(known[result], known)) != encode(rows):
        raise ValueError("different parent journal dependencies")
    return known[result]["payload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--additional",
        nargs=2,
        action="append",
        default=[],
        metavar=("BUNDLE", "SHA256"),
    )
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    print(encode(replay(additional=args.additional, journal=args.journal)).decode())


if __name__ == "__main__":
    main()
