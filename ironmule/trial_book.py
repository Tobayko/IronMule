"""Resume a measured offline CPU replay from the local experience journal.

The caller supplies the same content digest after a restart. Re-derive
every decision from its original costs before appending. A changed
prefix, imported entry or stale checkpoint cannot advance the journal.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from . import _experience_store as store
from .experience import Memory
from .trial_evidence import FORMAT, LIMIT, Study
from .trial_history import digest, require
from .trial_replay import replay

ROOT_KIND = "operator.replay.source"
PANEL_KIND = "operator.replay.task"


def _make(origin, scope, kind, payload, dependencies, files):
    artifacts = {name: store.sha(v) for name, v in files.items()}
    row = store.body(origin, kind, scope, payload, artifacts, dependencies)
    return store.encode(row), {artifacts[name]: data for name, data in files.items()}


def _append(memory, study, data, expected, report, traces, previous):
    scope = {
        "format": FORMAT,
        "input_sha256": expected,
        "hardware": study.hardware,
        "design": study.design,
        "model": study.model,
        "parent": study.parent,
        "protocol": study.protocol,
    }
    policy = {
        "training": report["history_sha256"],
        "commitments": report["first_choices_sha256"],
        "attempts": report["attempt_limit"],
        "fixed": report["fixed_arm"],
        "activation_allowed": False,
        "source": "supplied_data",
    }
    with store.session(memory.root, write=True) as (db, origin):
        records = [
            entry
            for entry in store.scan(db, origin)
            if entry["kind"] in (ROOT_KIND, PANEL_KIND)
            and entry["scope"].get("input_sha256") == expected
        ]
        require(all(not r["imported"] and r["origin"] == origin for r in records))
        require(len(records) <= len(traces) + 1)
        if previous is not None:
            require(bool(records) and records[-1]["id"] == previous)
        chain = [
            _make(
                origin,
                scope,
                ROOT_KIND,
                policy,
                [],
                {"study.json": data, "training.json": study.history().dump()},
            )
        ]
        for i, trace in enumerate(traces):
            payload = {
                "index": i,
                "sample": trace["sample"],
                "activation_allowed": False,
            }
            chain.append(
                _make(
                    origin,
                    scope,
                    PANEL_KIND,
                    payload,
                    [store.sha(chain[-1][0])],
                    {"decisions.json": store.encode(trace)},
                )
            )
        for row, (raw, _) in zip(records, chain[: len(records)], strict=True):
            require(row["id"] == store.sha(raw))
        for body, blobs in chain[len(records) :]:
            require(store.put(db, body, blobs, imported=False) == store.sha(body))
        return {
            "source_id": store.sha(chain[0][0]),
            "tip": store.sha(chain[-1][0]),
            "added": len(chain) - len(records),
            "verified": len(records),
        }


def evaluate(
    data: bytes,
    expected: str,
    *,
    memory: Memory | None = None,
    count=None,
    previous=None,
):
    """Count is the absolute target. An identical request cannot add another trial."""
    require(memory is None or type(memory) is Memory)
    require(previous is None or (memory is not None and digest(previous)))
    study = Study.restore(data, expected)
    result, traces = replay(study, count=count)
    journal = None
    if memory is not None:
        journal = _append(memory, study, data, expected, result, traces, previous)
    return result | {
        "input_sha256": expected,
        "journal": journal,
        "stored": journal is not None,
    }


def read(path: Path):
    """Read exactly one bounded regular data file without following its final symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= LIMIT)
        payload = source.read(LIMIT + 1)
        require(len(payload) == info.st_size)
        return payload
