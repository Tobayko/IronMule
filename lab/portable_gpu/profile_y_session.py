"""One local supervisor journal per externally identified bounded-Y trial.

The supervisor owns the study ID, expected device, and latest record ID.
Never derive these values or the separately captured receipt digest from
the worker's result. This module cannot start a pod or change service.
"""

from __future__ import annotations

import secrets
import tempfile
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, DIGEST, KEY, encode, locked, sha

from . import profile_y_panel as panel

PIN = "8eeae088023fb7bd04f573d0f0a8b9ac91c5a772f879250892869a1f3fce9fc9"
_STAGES = ("bounded-y.begin", "bounded-y.capture", "bounded-y.review")
_DENY = {"g2": False, "serving_authorized": False}


def _require(ok, reason):
    if not ok:
        raise ValueError(f"invalid bounded-Y session ({reason})")


def _digest(value):
    return type(value) is str and DIGEST.fullmatch(value) and value != "0" * 64


def _identity(run, device):
    _require(
        _digest(run) and _digest(device) and len({run, device, PIN, panel.BUILD}) == 4,
        "external identity",
    )
    return {"study": run, "device": device, "manifest": PIN, "protocol": panel.VERSION}


class Review:
    """Controller-side operations. Keep this directory off the measured device."""

    def __init__(self, state, *, study, device):
        scope = _identity(study, device)
        state = Path(state).absolute()
        _require(state.resolve() == state, "unsafe parent")
        self.root = state / "bounded-y" / scope["study"]
        self.memory = experience.Memory(self.root / "observations")
        self.study = study
        self.device = device

    def _records(self, count, anchor):
        _require(
            _digest(anchor)
            and self.root.resolve() == self.root
            and all((self.memory.root / f).is_file() for f in (DB, KEY)),
            "missing state",
        )
        self.memory.verify()
        rows = list(self.memory.entries())
        _require(
            len(rows) == count and rows[-1]["id"] == anchor, "stale supervisor record"
        )
        scope = _identity(self.study, self.device)
        for i, row in enumerate(rows):
            _require(
                not row["imported"]
                and row["kind"] == _STAGES[i]
                and row["scope"] == scope
                and row["dependencies"] == ([rows[i - 1]["id"]] if i else []),
                "scope or provenance",
            )
        nonce = rows[0]["payload"]["challenge"]
        _require(
            _digest(nonce)
            and nonce not in (self.study, self.device, PIN, panel.BUILD)
            and encode(rows[0]["payload"]) == encode(dict(_DENY, challenge=nonce))
            and not rows[0]["artifacts"],
            "challenge",
        )
        if count >= 2:
            receipt = rows[1]["payload"]["receipt"]
            _require(
                _digest(receipt)
                and receipt not in (nonce, self.study, self.device, PIN, panel.BUILD)
                and encode(rows[1]["payload"]) == encode(dict(_DENY, receipt=receipt))
                and not rows[1]["artifacts"],
                "receipt",
            )
        return rows

    def begin(self, bundle):
        """Reserve this study once. Persist the returned ID independently before dispatch."""
        challenge = secrets.token_hex(32)
        _require(challenge != self.study, "study reused")
        panel._bound(Path(bundle), PIN, challenge, self.device)
        _require(self.root.resolve() == self.root, "unsafe study")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        with locked(self.root):
            key = self.memory.append(
                _STAGES[0],
                _identity(self.study, self.device),
                dict(_DENY, challenge=challenge),
            )
            self._records(1, key)
            return key, (PIN, challenge, self.device)

    def capture(self, begin_id, transport_digest):
        """Record the digest from the separate supervisor channel before archive transfer."""
        _require(
            self.root.is_dir() and self.root.resolve() == self.root, "missing study"
        )
        with locked(self.root):
            first = self._records(1, begin_id)[0]
            _require(
                _digest(transport_digest)
                and transport_digest
                not in (
                    begin_id,
                    first["payload"]["challenge"],
                    self.study,
                    self.device,
                    PIN,
                    panel.BUILD,
                ),
                "transport digest",
            )
            key = self.memory.append(
                _STAGES[1],
                first["scope"],
                dict(_DENY, receipt=transport_digest),
                dependencies=[begin_id],
            )
            self._records(2, key)
            return key

    def _check(self, rows, data, bundle, previous):
        receipt = rows[1]["payload"]["receipt"]
        _require(sha(data) == receipt, "archive changed")
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            candidate = Path(tmp) / "bounded-y.zip"
            candidate.write_bytes(data)
            proof = panel.verify(
                candidate,
                receipt,
                Path(bundle),
                Path(previous),
                pin=PIN,
                challenge=rows[0]["payload"]["challenge"],
                device=self.device,
            )
        summary = panel._summary(proof["comparisons"])
        _require(
            proof["version"] == panel.VERSION
            and proof["receipt"] == receipt
            and proof["manifest"] == PIN
            and proof["hardware"]["device_sha256"] == self.device
            and proof["g2"] is proof["serving_authorized"] is False
            and proof["isolated_pick"] in (None, panel.MODE)
            and encode(summary) == encode({k: proof[k] for k in summary})
            and encode(panel._diagnostics(proof["comparisons"]))
            == encode(proof["diagnostics"]),
            "replay inconsistency",
        )
        return proof

    def record(self, capture_id, archive, bundle, previous):
        """Keep vetoes and their raw frames too. Return the new external replay anchor."""
        path = Path(archive)
        _require(
            self.root.is_dir() and self.root.resolve() == self.root, "missing study"
        )
        with locked(self.root):
            rows = self._records(2, capture_id)
            _require(
                path.is_file()
                and not path.is_symlink()
                and 0 < path.stat().st_size <= 32 << 20,
                "archive type",
            )
            data = path.read_bytes()
            proof = self._check(rows, data, bundle, previous)
            report = encode(proof)
            key = self.memory.append(
                _STAGES[2],
                rows[0]["scope"],
                dict(_DENY, report=sha(report)),
                dependencies=[capture_id],
                artifacts={"bounded-y.zip": data, "report.json": report},
            )
            self._records(3, key)
            return key

    def replay(self, review_id, bundle, previous):
        """Regrade from the journal, including after process restart. No serving writes."""
        _require(
            self.root.is_dir() and self.root.resolve() == self.root, "missing study"
        )
        with locked(self.root):
            rows = self._records(3, review_id)
            data = self.memory.read_artifact(review_id, "bounded-y.zip")
            proof = self._check(rows, data, bundle, previous)
            raw = encode(proof)
            review = rows[-1]
            _require(
                self.memory.read_artifact(review_id, "report.json") == raw
                and encode(review["payload"]) == encode(dict(_DENY, report=sha(raw)))
                and review["artifacts"]
                == {"bounded-y.zip": sha(data), "report.json": sha(raw)},
                "stored verdict changed",
            )
            return proof
