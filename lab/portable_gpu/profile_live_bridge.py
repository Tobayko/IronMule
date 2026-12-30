"""One supervised live-Y experiment. No provider, deployment or serving access.

Keep the supervisor's directory and transport tip independent of the worker,
the downloaded copies and the local journals. Close the lease immediately
after collect(), including on error. Complete J16 locally after shutdown.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import tarfile
from pathlib import Path

from ironmule._experience_store import encode, locked, sha

from . import profile_live_binding as binding
from . import profile_live_chain as chain
from . import profile_live_pair as paired
from . import profile_live_review as mixed
from . import profile_y_bridge as storage

require = paired.require
ORDER = ("begin", "capture", "review", "pair-begin", "pair-capture", "pair-review")


def package(bundle, worker):
    """Ship just the two exact manifests, workers, readers and fixture inputs."""
    bundle, worker = Path(bundle), Path(worker)
    binding.check_worker(bundle)
    _, manifest = paired._manifest(worker)
    require(
        worker.resolve() == worker.absolute()
        and paired.frames.checked(worker / "panel.json", chain.PIN) == manifest,
        "unbound J16 package",
    )
    files = {}
    for folder, root, pin, build in (
        ("screening", bundle, mixed.PIN, mixed.panel.BUILD),
        ("pair", worker, chain.PIN, paired.BUILD),
    ):
        members = json.loads(paired.frames.checked(root / "panel.json", pin))["files"]
        for name, digest in {
            **members,
            "panel.json": pin,
            "compile-only.json": build,
        }.items():
            files[folder + "/" + name] = paired.frames.checked(root / name, digest)
    files["inventory.txt"] = "".join(
        f"{sha(raw)}  {name}\n" for name, raw in sorted(files.items())
    ).encode("ascii")
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = (
                0o500
                if name.split("/")[-1] in (*mixed.panel.ARMS, *paired.pair.ARMS)
                else 0o400
            )
            tar.addfile(entry, io.BytesIO(raw))
    result = gzip.compress(output.getvalue(), compresslevel=6, mtime=0)
    require(0 < len(result) < 4_000_000, "excessive payload")
    return result


class Supervisor:
    """One external study ID and six write-once supervisor checkpoints."""

    def __init__(
        self, base, *, study, observations, state, bundle, previous, worker, fixture
    ):
        self.study = storage._digest(study)
        self.root = storage._path(base, study)
        self.observed = storage._path(observations, study)
        self.state = Path(state).absolute()
        self.memory = storage._path(self.state / mixed.panel.MODE, study)
        self.bundle, self.previous = Path(bundle), Path(previous)
        self.worker, self.fixture = Path(worker), Path(fixture)
        stores = (self.root, self.observed, self.memory)
        for i, path in enumerate(stores):
            for other in (
                *stores[i + 1 :],
                self.bundle,
                self.worker,
                self.previous,
                self.fixture,
            ):
                other = other.resolve()
                require(
                    not path.is_relative_to(other) and not other.is_relative_to(path),
                    "overlapping study directories",
                )

    def _claim(self):
        require(
            not os.path.lexists(self.observed) and not os.path.lexists(self.memory),
            "existing study",
        )
        for path in (self.root, self.observed):
            require(path.resolve() == path, "redirected study")
            path.mkdir(mode=0o700, parents=True, exist_ok=False)
            fd = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        storage._save(self.root, "study", self.study.encode())

    def _check(self):
        require(
            all(p.resolve() == p and p.is_dir() for p in (self.root, self.observed)),
            "missing or redirected checkpoint",
        )
        claim = self.root / "study"
        require(
            not claim.is_symlink()
            and claim.is_file()
            and claim.read_bytes() == self.study.encode(),
            "wrong study",
        )
        names = {p.name for p in self.root.iterdir()} - {"study"}
        require(names == set(ORDER[: len(names)]), "incomplete checkpoint chain")
        rows = []
        tip = None
        for stage in ORDER[: len(names)]:
            path = self.root / stage
            require(
                path.is_file() and not path.is_symlink() and path.stat().st_size == 64,
                "unsafe checkpoint",
            )
            pin = storage._digest(path.read_text(encoding="ascii"))
            row = storage._read(self.observed, stage, pin)
            fields = {"stage", "study", "id", "prior"}
            if stage == "begin":
                fields.update(("device", "package"))
            if stage.endswith("capture"):
                fields.add("receipt")
            require(set(row) == fields and row["prior"] == tip, "changed checkpoint")
            for key in fields - {"stage", "study", "prior"}:
                storage._digest(row[key])
            tip = pin
            rows.append(row)
        return rows, tip

    def _save(self, stage, anchor, **fields):
        with locked(self.root):
            rows, tip = self._check()
            require(
                len(rows) < len(ORDER) and ORDER[len(rows)] == stage,
                "invalid checkpoint order",
            )
            raw = encode(
                {
                    "stage": stage,
                    "study": self.study,
                    "prior": tip,
                    "id": anchor,
                    **fields,
                }
            )
            storage._save(self.observed, stage + ".json", raw)
            digest = sha(raw)
            storage._save(self.root, stage, digest.encode())
            require(
                self._check() == (rows + [json.loads(raw)], digest),
                "unconfirmed checkpoint",
            )
            return digest

    def _followup(self, rows):
        return chain.Followup(
            self.state,
            study=self.study,
            device=rows[0]["device"],
            review_id=rows[2]["id"],
            receipt=rows[1]["receipt"],
            bundle=self.bundle,
            previous=self.previous,
            worker=self.worker,
            fixture=self.fixture,
        )

    def collect(self, link):
        """One upload. Persist each transport digest before fetching its bytes."""
        payload = package(self.bundle, self.worker)
        paired.pair._host(self.fixture)
        self._claim()
        device = storage._digest(link.prepare(payload))
        parent = mixed.Review(self.state, study=self.study, device=device)
        first, pins = parent.begin(self.bundle)
        self._save("begin", first, device=device, package=sha(payload))
        digest = storage._digest(link.start("panel", pins))
        mark = parent.capture(first, digest)
        self._save("capture", mark, receipt=digest)
        path = storage._receive(link.download("panel"), "panel", self.observed, digest)
        key = parent.record(mark, path, self.bundle, self.previous)
        proof = parent.replay(key, self.bundle, self.previous)
        require(
            proof["receipt"] == digest and proof["hardware"]["device_sha256"] == device,
            "changed J8 transfer",
        )
        tip = self._save("review", key)
        if proof["isolated_pick"] is None:
            return tip
        chain._ready(proof)
        rows, verified = self._check()
        require(verified == tip, "lost J8 anchor")
        second = self._followup(rows)
        first, pins = second.begin()
        self._save("pair-begin", first)
        link.allow_pair(key)
        digest = storage._digest(link.start("pair", pins))
        mark = second.capture(first, digest)
        tip = self._save("pair-capture", mark, receipt=digest)
        storage._receive(link.download("pair"), "pair", self.observed, digest)
        return tip

    def _audit(self, tip):
        rows, anchor = self._check()
        require(tip == anchor and len(rows) in (3, 5, 6), "stale or incomplete study")
        require(
            sha(package(self.bundle, self.worker)) == rows[0]["package"],
            "different workers",
        )
        required = {row["stage"] + ".json" for row in rows} | {"panel.zip"}
        if len(rows) > 3:
            required.add("pair.zip")
        require(
            {p.name for p in self.observed.iterdir()} == required,
            "missing or extra observation",
        )
        storage._check_transfer(self.observed / "panel.zip", rows[1]["receipt"])
        if len(rows) > 3:
            storage._check_transfer(self.observed / "pair.zip", rows[4]["receipt"])
        else:
            require(not os.path.lexists(self.memory / "paired"), "pair after veto")
        return rows

    def finish(self, tip):
        """Call after teardown. Return a new anchor only for an accepted J16 archive."""
        rows = self._audit(tip)
        require(len(rows) != 6, "already finished")
        if len(rows) == 3:
            self.replay(tip)
            return tip
        follow = self._followup(rows)
        final = follow.record(rows[4]["id"], self.observed / "pair.zip")
        require(self._check() == (rows, tip), "changed during review")
        return self._save("pair-review", final)

    def replay(self, tip):
        """After a restart, require the independently recorded terminal anchor."""
        rows = self._audit(tip)
        require(len(rows) in (3, 6), "ungraded J16")
        parent = mixed.Review(self.state, study=self.study, device=rows[0]["device"])
        j8 = parent.replay(rows[2]["id"], self.bundle, self.previous)
        require(
            [r["id"] for r in parent.memory.entries()] == [r["id"] for r in rows[:3]]
            and j8["receipt"] == rows[1]["receipt"]
            and (j8["isolated_pick"] is None) == (len(rows) == 3),
            "wrong J8 chain",
        )
        j16 = None
        if len(rows) == 6:
            chain._ready(j8)
            follow = self._followup(rows)
            j16 = follow.replay(rows[5]["id"])
            require(
                [r["id"] for r in follow.memory.entries()]
                == [r["id"] for r in rows[3:]]
                and j16["hardware"] == j8["hardware"]
                and j16["receipt"] == rows[4]["receipt"],
                "wrong J16 chain",
            )
        require(self._audit(tip) == rows, "study changed during replay")
        return {
            "study": self.study,
            "tip": tip,
            "hardware": j8["hardware"],
            "j8": j8["receipt"],
            "j16": j16["receipt"] if j16 else None,
            "isolated_pass": j16 is not None and j16["isolated_pass"],
            **paired.DENY,
        }
