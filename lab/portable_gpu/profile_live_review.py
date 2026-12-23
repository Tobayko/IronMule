"""Supervisor journal for one live-Y experiment. Keep external anchors off the worker."""

from __future__ import annotations

import secrets
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, DIGEST, KEY, encode, locked, sha

from . import generation_bundle
from . import profile_live_panel as panel

PIN = "bdd77d9f71154c8b0dce5b3236ff769483347d135b8637007275aa967ae0f1e6"
KINDS = ("live-y.begin", "live-y.capture", "live-y.review")


def _distinct(*values):
    pins = (*values, PIN, panel.BUILD, "0" * 64)
    panel.require(
        all(type(p) is str and DIGEST.fullmatch(p) for p in pins)
        and len(set(pins)) == len(pins),
        "invalid or overlapping supervisor pins",
    )


class Review:
    """Persist the returned ID separately after every transition. No device or service writes."""

    def __init__(self, state, *, study, device):
        _distinct(study, device)
        self.study = study
        self.device = device
        self.root = Path(state).absolute() / panel.MODE / study
        self.memory = experience.Memory(self.root / "observations")
        self.scope = {
            "study": study,
            "device": device,
            "manifest": PIN,
            "protocol": panel.VERSION,
        }

    def _open(self):
        panel.require(
            self.root.resolve() == self.root and self.root.is_dir(),
            "missing or redirected study",
        )
        return locked(self.root)

    def _load(self, count, anchor):
        _distinct(self.study, self.device, anchor)
        panel.require(
            self.memory.root.resolve() == self.memory.root
            and all((self.memory.root / name).is_file() for name in (DB, KEY)),
            "missing state",
        )
        self.memory.verify()
        rows = list(self.memory.entries())
        panel.require(
            len(rows) == count and rows[-1]["id"] == anchor, "stale supervisor record"
        )
        values = []
        for i, row in enumerate(rows):
            field = ("challenge", "receipt", "report")[i]
            value = row["payload"].get(field)
            values.append(value)
            panel.require(
                row["kind"] == KINDS[i]
                and row["scope"] == self.scope
                and not row["imported"]
                and row["dependencies"] == ([rows[i - 1]["id"]] if i else [])
                and encode(row["payload"]) == encode({**panel.DENY, field: value})
                and (i == 2 or not row["artifacts"]),
                "wrong provenance or authority",
            )
        _distinct(self.study, self.device, *values, *(row["id"] for row in rows))
        return rows

    def _append(self, rows, payload, artifacts=None):
        i = len(rows)
        anchor = self.memory.append(
            KINDS[i],
            self.scope,
            {**panel.DENY, **payload},
            dependencies=[rows[-1]["id"]] if rows else [],
            artifacts=artifacts,
        )
        self._load(i + 1, anchor)
        return anchor

    def begin(self, bundle):
        challenge = secrets.token_hex(32)
        pins = (PIN, self.study, challenge, self.device)
        panel.bound(Path(bundle), *pins)
        panel.require(self.root.resolve() == self.root, "redirected study")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        with self._open():
            return self._append([], {"challenge": challenge}), pins

    def capture(self, begin_id, transport_digest):
        """Use only the independent supervisor's digest, before importing any worker file."""
        with self._open():
            rows = self._load(1, begin_id)
            _distinct(
                self.study,
                self.device,
                begin_id,
                rows[0]["payload"]["challenge"],
                transport_digest,
            )
            return self._append(rows, {"receipt": transport_digest})

    def _grade(self, rows, data, bundle, previous):
        receipt = rows[1]["payload"]["receipt"]
        panel.require(sha(data) == receipt, "archive changed")
        report = panel.verify(
            data,
            receipt,
            Path(bundle),
            Path(previous),
            pin=PIN,
            study=self.study,
            challenge=rows[0]["payload"]["challenge"],
            device=self.device,
        )
        cells = report["comparisons"]
        summary = panel.summary(cells)
        panel.require(
            report["version"] == panel.VERSION
            and report["manifest"] == PIN
            and report["study"] == self.study
            and report["receipt"] == receipt
            and report["hardware"]["device_sha256"] == self.device
            and report["g2"] is report["serving_authorized"] is False
            and encode(summary) == encode({k: report[k] for k in summary})
            and encode(panel.common._diagnostics(cells))
            == encode(report["diagnostics"]),
            "inconsistent isolated replay",
        )
        return report

    def record(self, capture_id, archive, bundle, previous):
        with self._open():
            rows = self._load(2, capture_id)
            data = generation_bundle._read(Path(archive), 32 << 20)
            raw = encode(self._grade(rows, data, bundle, previous))
            return self._append(
                rows, {"report": sha(raw)}, {"live-y.zip": data, "report.json": raw}
            )

    def replay(self, review_id, bundle, previous):
        with self._open():
            rows = self._load(3, review_id)
            data = self.memory.read_artifact(review_id, "live-y.zip")
            report = self._grade(rows, data, bundle, previous)
            raw = encode(report)
            panel.require(
                self.memory.read_artifact(review_id, "report.json") == raw
                and rows[2]["payload"]["report"] == sha(raw)
                and rows[2]["artifacts"]
                == {"live-y.zip": sha(data), "report.json": sha(raw)},
                "stored report mismatch",
            )
            return report
