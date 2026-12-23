"""One local J16 follow-up per successfully replayed live-Y experiment.

A separate supervisor retains each returned ID and the digests of both
transfers. Neither the worker nor this journal can authorize serving.
"""

from __future__ import annotations

import secrets
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, KEY, encode, locked, sha

from . import generation_bundle, profile_y_bridge
from . import profile_live_pair as paired
from . import profile_live_review as mixed

PIN = "da70d4c83331ce585f8eff5e93e9b74362a6d94db51680cfeb6b91d7aa451a5b"
KINDS = ("live-pair.begin", "live-pair.capture", "live-pair.review")
FIELDS = ("challenge", "receipt", "report")
require = paired.require


def _ready(report):
    """Check all coordinates and recompute each win independently of the pick."""
    cells = report["comparisons"]
    require(
        report["version"] == mixed.panel.VERSION
        and report["manifest"] == mixed.PIN
        and report["isolated_pick"] == mixed.panel.MODE
        and report["g2"] is report["serving_authorized"] is False
        and len(cells) == 198
        and report["wins"] == 198
        and report["ties"] == report["losses"] == 0,
        "J8 veto or incomplete study",
    )
    grid = (
        (n, b, order, i)
        for n in mixed.panel.ROWS
        for b in range(3)
        for order in paired.frames.ORDERS
        for i in range(3)
    )
    for cell, key in zip(cells, grid, strict=True):
        a, b, aa = (cell[k] for k in ("A", "B", "AA"))
        require(
            encode([cell[k] for k in ("rows", "block", "order", "case")]) == encode(key)
            and all(type(t) in (float, int) and 0 < t < 1e9 for t in (a, b, aa))
            and b < min(a, aa)
            and cell["gain"] == 1 - b / min(a, aa)
            and cell["gain"] > 0,
            "J8 control or grid mismatch",
        )


class Followup:
    """Durably bind a second challenge to the first journal's external anchor."""

    def __init__(
        self,
        state,
        *,
        study,
        device,
        review_id,
        receipt,
        bundle,
        previous,
        worker,
        fixture,
    ):
        mixed._distinct(PIN, paired.BUILD, study, device, review_id, receipt)
        self.parent = mixed.Review(state, study=study, device=device)
        self.review_id = review_id
        self.receipt = receipt
        self.bundle, self.previous = Path(bundle), Path(previous)
        self.worker, self.fixture = Path(worker), Path(fixture)
        self.root = self.parent.root / "paired"
        self.memory = experience.Memory(self.root / "observations")
        self.scope = {
            "study": study,
            "device": device,
            "j8_review": review_id,
            "j8_receipt": receipt,
            "manifest": PIN,
            "protocol": paired.VERSION,
        }

    def _parent(self):
        report = self.parent.replay(self.review_id, self.bundle, self.previous)
        require(
            report["receipt"] == self.receipt
            and report["study"] == self.parent.study
            and report["hardware"]["device_sha256"] == self.parent.device,
            "different J8 observation",
        )
        _ready(report)
        return report["hardware"]

    def _pins(self, challenge):
        return (
            PIN,
            self.parent.study,
            self.review_id,
            self.receipt,
            challenge,
            self.parent.device,
        )

    def _open(self):
        require(
            self.root.resolve() == self.root and self.root.is_dir(), "missing follow-up"
        )
        return locked(self.root)

    def _distinct(self, *values):
        mixed._distinct(
            PIN,
            paired.BUILD,
            self.parent.study,
            self.parent.device,
            self.review_id,
            self.receipt,
            *values,
        )

    def _load(self, count, anchor):
        require(
            self.memory.root.resolve() == self.memory.root
            and all((self.memory.root / k).is_file() for k in (DB, KEY)),
            "missing pair journal",
        )
        self.memory.verify()
        rows = list(self.memory.entries())
        require(len(rows) == count and rows[-1]["id"] == anchor, "stale pair anchor")
        values = []
        for i, row in enumerate(rows):
            key = FIELDS[i]
            value = row["payload"].get(key)
            values.extend((value, row["id"]))
            require(
                row["kind"] == KINDS[i]
                and row["scope"] == self.scope
                and not row["imported"]
                and row["dependencies"] == ([rows[i - 1]["id"]] if i else [])
                and encode(row["payload"]) == encode({**paired.DENY, key: value})
                and (i == 2 or not row["artifacts"]),
                "wrong pair provenance",
            )
        self._distinct(*values)
        return rows

    def _append(self, rows, value, artifacts=None):
        i = len(rows)
        anchor = self.memory.append(
            KINDS[i],
            self.scope,
            {**paired.DENY, FIELDS[i]: value},
            dependencies=[rows[-1]["id"]] if rows else [],
            artifacts=artifacts,
        )
        self._load(i + 1, anchor)
        return anchor

    def begin(self):
        """Return launch arguments only after the external J8 review replays cleanly."""
        self._parent()
        challenge = secrets.token_hex(32)
        self._distinct(challenge)
        pins = self._pins(challenge)
        paired.bound(self.worker, *pins)
        paired.pair._host(self.fixture)
        require(self.root.resolve() == self.root, "redirected pair study")
        self.root.mkdir(mode=0o700, exist_ok=False)
        with self._open():
            return self._append([], challenge), pins

    def capture(self, begin_id, transport_digest):
        """Record the supervisor's independent digest before opening a returned archive."""
        with self._open():
            rows = self._load(1, begin_id)
            self._distinct(begin_id, rows[0]["payload"]["challenge"], transport_digest)
            return self._append(rows, transport_digest)

    def _grade(self, rows, data):
        receipt = rows[1]["payload"]["receipt"]
        require(sha(data) == receipt, "changed J16 transfer")
        result = paired.verify(
            data,
            receipt,
            self.worker,
            self.fixture,
            pins=self._pins(rows[0]["payload"]["challenge"]),
            hardware=self._parent(),
        )
        passed = profile_y_bridge._passed(result, paired.pair.MODE, 18)
        return {**result, "isolated_pass": passed, **paired.DENY}

    def record(self, capture_id, archive):
        with self._open():
            rows = self._load(2, capture_id)
            data = generation_bundle._read(Path(archive), 32 << 20)
            raw = encode(self._grade(rows, data))
            return self._append(
                rows, sha(raw), {"live-pair.zip": data, "report.json": raw}
            )

    def replay(self, review_id):
        """Regrade both archives on restart. A complete isolated pass is still lab-only."""
        with self._open():
            rows = self._load(3, review_id)
            data = self.memory.read_artifact(review_id, "live-pair.zip")
            result = self._grade(rows, data)
            raw = encode(result)
            require(
                self.memory.read_artifact(review_id, "report.json") == raw
                and rows[-1]["payload"]["report"] == sha(raw)
                and rows[-1]["artifacts"]
                == {"live-pair.zip": sha(data), "report.json": sha(raw)},
                "stored pair report mismatch",
            )
            return result
