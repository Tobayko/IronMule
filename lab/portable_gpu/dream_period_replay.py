"""Audit the measured counters of two isolated CPU observers.

This archive deliberately contains no runnable imagery or model parameters.
Each stream has a digest over the *original* counters interleaved with
all scalar results. Rebuild that stream from the recorded counters and
an independent integer reference before interpreting any reported saving.
An instruction count is neither a cycle count nor a latency prediction.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_lanes500_oracle as oracle
from . import dream_period720_audit as review
from .dream_match import need

DATA = Path(__file__).parent / "results" / "q4k-paired-host-20261230.json"
DIGEST = "f46b4d25841c32b5a3486f02c68798fd71dbe78b3a74418e7d6a41209f078025"
MAPS = "1ddb8c7e929537d4b5d701a58cd974478272a59099fc724ffd4a8f0919ac9d3d"
group = review.group


@dataclass(frozen=True)
class _Sites:
    entries: tuple[str, ...]
    begin: int
    leave: int


@dataclass(frozen=True)
class _Trace:
    kind: str
    physical: tuple[int, ...]
    program: _Sites


def _trace(item, label, kind):
    expected = review.CONTROL if label == "control" else review.host.PAGES
    need(item["kind"] == kind and item["code"] == expected[kind], "wrong observer")
    return _Trace(
        kind,
        tuple(item["physical"]),
        _Sites(tuple(item["entries"]), item["begin"], item["leave"]),
    )


def fixtures():
    """Both ends of expert storage, every legal width, including empty groups."""
    groups = defaultdict(list)
    lengths = (2, 26, 55, 193, 256, 7, 31, 151, 108)
    for legacy, maximum in [(False, 16), (True, 8)]:
        for i in range(maximum + 1):
            n = max(i, lengths[(2 * i + int(legacy)) % len(lengths)])
            for last, e in enumerate((0, 255)):
                first = n + 255 if last else 0
                second = (n + 254 if last else 1) if i > 8 else group.MISSING
                low = 8 * n - i if last else 0
                labels = tuple((8 * n - 1 - 3 * j if last else 5 * j) for j in range(i))
                c = group.Case(n, e, low, first, second, labels, -1, 7, legacy)
                groups[review.parent.path(c)].append(c)
    for name in ("fold", "pair", "single"):
        for i in range(0, len(groups[name]), 12):
            yield name, tuple(groups[name][i : i + 12])


def _counters(text, total):
    need(0 < total < 8 << 20 and len(text) <= 50000, "unbounded trace")
    obj = zlib.decompressobj()
    raw = obj.decompress(base64.b64decode(text, validate=True), total + 1)
    need(
        obj.eof
        and len(raw) == total
        and not obj.unused_data
        and not obj.unconsumed_tail,
        "changed trace length",
    )
    return raw


def _recover(view, data, cases, truths, *, changed):
    stride = review.HEADER.size + len(view.physical) * review.SITE.size
    sizes = [stride * (16 if c.width > 8 else 8) for c in cases]
    raw = _counters(data["counters"], sum(sizes))
    pos = 0
    pieces = []
    for size, truth in zip(sizes, truths, strict=True):
        pieces.extend((raw[pos : pos + size], truth))
        pos += size
    restored = b"".join(pieces)
    need(
        sha(restored) == data["digest"],
        "restored output differs from original worker bytes",
    )
    return review.measure(view, cases, truths, restored, changed=changed)


def _failures(items):
    counts = Counter()
    for item in items:
        m = re.fullmatch(
            r"rejected ([-a-z0-9]+) sample=(-?\d+) cta=(-?\d+) pc=(-?\d+) t=(-?\d+) line=(\d+)",
            item["diagnostic"],
        )
        need(m is not None, "missing fault diagnosis")
        if m[1] == "weight-address":
            need(
                int(m[2]) == int(m[3]) == 0 and int(m[4]) == item["position"],
                "wrong fault location",
            )
        counts[m[1]] += 1
    need(
        len({r["image"] for r in items}) == len({r["challenge"] for r in items}) == 42
        and counts
        == Counter(
            {
                "weight-address": 26,
                "timing-predicate": 6,
                "missing-pair-gate": 3,
                "missing-width-gate": 2,
                "missing-page-sentinel": 5,
            }
        ),
        "incomplete fault panel",
    )
    return dict(counts)


def replay(raw):
    need(type(raw) is bytes and sha(raw) == DIGEST, "changed counter archive")
    doc = json.loads(raw)
    need(
        doc["schema"] == "ironmule.paired-shadow/1"
        and sha(encode(doc["threads"])) == MAPS
        and sha(encode(doc["compilation"])) == review.host.reader.RECEIPT
        and doc["performance"] is None
        and all(doc[k] is False for k in review.host.reader.full.builder.DENY),
        "wrong build or scope",
    )
    baseline, delta = Counter(), Counter()
    words = groups = 0
    for (kind, cases), entry in zip(fixtures(), doc["batches"], strict=True):
        truths = tuple(oracle.operand(c)[1] if c.width else b"" for c in cases)
        need(
            kind == entry["kind"]
            and [sha(c.header()) for c in cases] == entry["headers"]
            and [sha(t) for t in truths] == entry["answers"],
            "fixture changed",
        )
        rows = []
        for label in ("control", "reader"):
            view = _trace(doc["threads"][label][kind], label, kind)
            rows.append(
                _recover(view, entry[label], cases, truths, changed=label == "reader")
            )
        for case, left, right in zip(cases, *rows, strict=True):
            change = {k: right[k] - v for k, v in left.items()}
            saved = (128 if case.width > 8 else 64) if case.width else 0
            need(
                all(
                    v
                    == (
                        -saved
                        if k in ("issued", "setup", "enabled")
                        else -32 * saved
                        if k == "lanes"
                        else 0
                    )
                    for k, v in change.items()
                ),
                "unexpected instruction or memory change",
            )
            baseline.update(left)
            delta.update(change)
            words += 1024 * case.width
            groups += 1
    summary = {
        "baseline": dict(baseline),
        "delta": dict(delta),
        "groups": groups,
        "compared": words,
    }
    need(
        encode(summary) == encode(doc["summary"])
        and groups == 52
        and words == 352256
        and sum(doc["checks"].values()) == 123,
        "incomplete comparison",
    )
    return {
        "summary": summary,
        "issued_reduction_fraction": -delta["issued"] / baseline["issued"],
        "faults": _failures(doc["faults"]),
        "negative_checks": doc["checks"],
        "gpu_measured": False,
        "performance": None,
        "eligible": False,
    }


if __name__ == "__main__":
    print(
        json.dumps(replay(DATA.read_bytes()), indent=2, allow_nan=False, sort_keys=True)
    )
