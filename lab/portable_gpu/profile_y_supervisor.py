"""Supervisor-owned checkpoints for the private J8 and J16 transport.

Keep this directory on the controller, outside both the worker transfer
directory and the Review journal. Replay uses only this supervisor's tip.
"""

from __future__ import annotations

import os
from pathlib import Path

from ironmule._experience_store import locked

from . import profile_y_bridge as bridge

ORDER = ("begin", "capture", "review", "pair", "complete")


def _need(value):
    if not value:
        raise ValueError("unverified supervisor checkpoint")


class Supervisor:
    """One leased study. The caller supplies the study digest independently."""

    def __init__(self, base, *, study, observations, state):
        self.study = bridge._digest(study)
        self.root = bridge._path(base, study)
        self.observed = bridge._path(observations, study)
        self.memory = bridge._path(Path(state) / "bounded-y", study)
        roots = (self.root, self.observed, self.memory)
        for i, path in enumerate(roots):
            for other in roots[i + 1 :]:
                _need(not path.is_relative_to(other) and not other.is_relative_to(path))

    def claim(self):
        """Call before permitting the first action on the remote device."""
        _need(not self.observed.exists() and not self.memory.exists())
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        fd = os.open(self.root.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        with locked(self.root):
            bridge._save(self.root, "study", self.study.encode())

    def _checked(self):
        _need(
            self.root.resolve() == self.root
            and self.observed.resolve() == self.observed
        )
        path = self.root / "study"
        _need(
            not path.is_symlink()
            and path.is_file()
            and path.read_bytes() == self.study.encode()
        )
        names = {p.name for p in self.root.iterdir()} - {"study"}
        _need(len(names) <= len(ORDER) and names == set(ORDER[: len(names)]))
        prior = None
        for stage in ORDER[: len(names)]:
            path = self.root / stage
            _need(
                path.is_file() and not path.is_symlink() and path.stat().st_size == 64
            )
            anchor = bridge._digest(path.read_text(encoding="ascii"))
            self._verify(stage, anchor, prior)
            prior = anchor
        return len(names), prior

    def _verify(self, stage, anchor, prior):
        record = bridge._read(self.observed, stage, anchor)
        expected = {
            "begin": {"device", "begin", "package"},
            "capture": {"capture", "receipt"},
            "review": {"review"},
            "pair": {"receipt"},
            "complete": {"report"},
        }[stage]
        _need(record.get("prior") == prior)
        required = {"stage", "study"} | expected
        if prior is not None:
            required.add("prior")
        _need(set(record) == required)
        for name in expected:
            bridge._digest(record[name])

    def checkpoint(self, stage, anchor):
        """Acknowledge only after validating the external chain and syncing to disk."""
        _need(self.root.is_dir() and self.root.resolve() == self.root)
        with locked(self.root):
            n, prior = self._checked()
            _need(n < len(ORDER) and ORDER[n] == stage)
            self._verify(stage, anchor, prior)
            bridge._save(self.root, stage, anchor.encode("ascii"))
            return anchor

    def replay(self, *, bundle, previous, paired):
        """Called after teardown. No remote call, import or acquisition."""
        _need(self.root.is_dir() and self.root.resolve() == self.root)
        with locked(self.root):
            n, tip = self._checked()
            _need(n in (3, 5))
            result = bridge.replay(
                tip,
                study=self.study,
                state=self.memory.parent.parent,
                observations=self.observed.parent,
                bundle=bundle,
                previous=previous,
                paired=paired,
            )
            _need(
                (n, tip) == self._checked()
                and result["study"] == self.study
                and result["tip"] == tip
                and result["serving_authorized"] is result["g2"] is False
                and (result["j16"] is not None) == (n == 5)
            )
            return result
