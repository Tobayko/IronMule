"""No device or provider. Test the order of handoffs and the supervisor's vetoes."""

from __future__ import annotations

import contextlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import profile_y_bridge as a
from lab.portable_gpu.profile_y_supervisor import Supervisor


def _scores(mode, last=9):
    cases = []
    for n in a.panel.ROWS if mode == a.panel.MODE else [298]:
        for block in range(3):
            for order in (["A", "B", "AA"], ["B", "A", "AA"]):
                for i in range(3):
                    cases.append(
                        {
                            "rows": n,
                            "block": block,
                            "order": order,
                            "case": i,
                            "A": 12,
                            "B": 9,
                            "AA": 10,
                            "p95": {"A": 13, "B": 11, "AA": 12},
                            "spread": {"A": 0.1, "B": 0.2, "AA": 0.3},
                            "gain": 1 - 9 / 10,
                        }
                    )
    cases[-1].update(B=last, gain=1 - last / 10)
    report = (
        a.panel._summary(cases)
        if mode == a.panel.MODE
        else a.pair.rank({298: {mode: cases}})
    )
    return {
        **report,
        "comparisons": cases,
        "hardware": {"device_sha256": sha(b"device")},
        "receipt": sha(mode.encode()),
    }


@pytest.mark.parametrize("mode,count", [(a.panel.MODE, 198), (a.pair.MODE, 18)])
@pytest.mark.parametrize(
    "damage",
    ["order", "missing", "AA", "gain", "ties", "g2", "serving", "pick", "badtime"],
)
def test_summary_cannot_override_a_changed_last_cell(mode, count, damage):
    assert not a._passed(_scores(mode, 10), mode, count)
    assert not a._passed(_scores(mode, 11), mode, count)
    result = _scores(mode)
    assert a._passed(result, mode, count)
    last = result["comparisons"][-1]
    if damage == "order":
        last["order"] = ["A", "B", "AA"]
    elif damage == "missing":
        result["comparisons"].pop()
    elif damage == "AA":
        last["AA"] = last["B"]
    elif damage == "gain":
        last["gain"] = 0.5
    elif damage == "ties":
        score = result if mode == a.panel.MODE else result["summary"][mode]
        score["ties"] = False
    elif damage == "g2":
        result["g2"] = True
    elif damage == "serving":
        result["serving_authorized"] = True
    elif damage == "pick":
        result["isolated_pick"] = "fixed-k"
    else:
        last["B"] = float("nan")
    with pytest.raises(ValueError):
        a._passed(result, mode, count)


@pytest.fixture()
def controller(tmp_path):
    settings = {
        "study": sha(b"simulated lease"),
        "observations": tmp_path / "observations",
        "state": tmp_path / "memory",
    }
    owner = Supervisor(tmp_path / "anchors", **settings)
    owner.claim()
    return owner, settings


def test_only_one_supervisor_acknowledgement_and_no_restart_without_next_anchor(
    controller,
):
    owner, _ = controller
    owner.observed.mkdir(parents=True)
    tip = a._advance(
        owner.observed,
        lambda _, h: h,
        "begin",
        device=sha(b"gpu"),
        begin=sha(b"start"),
        package=sha(b"bundle"),
    )

    def submit(_):
        try:
            return owner.checkpoint("begin", tip)
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(submit, range(4))).count(tip) == 1
    with pytest.raises(ValueError):
        owner.replay(bundle=None, previous=None, paired=None)
    with pytest.raises(ValueError):
        a._advance(
            owner.observed,
            owner.checkpoint,
            "capture",
            prior=sha(b"wrong"),
            capture=sha(b"cap"),
            receipt=sha(b"file"),
        )
    assert not (owner.root / "capture").exists()


@pytest.mark.parametrize(
    "stop",
    ["begin", "capture", "transfer", "review", "veto", "pair", "complete", "both"],
)
def test_acknowledgement_and_callbacks_are_in_order(monkeypatch, controller, stop):
    owner, settings = controller
    steps = []

    def checkpoint(stage, digest):
        steps.append(stage)
        if stage == stop:
            return None
        return owner.checkpoint(stage, digest)

    class Link:
        def prepare(self, payload):
            steps.append("upload")
            return sha(b"device")

        def start(self, name, args):
            assert (owner.root / ("begin" if name == "panel" else "review")).is_file()
            if name == "pair":
                assert args == (
                    a.profile_trial.PAIR_BUILD,
                    (owner.root / "review").read_text(),
                    sha(b"device"),
                )
            steps.append("start " + name)
            return sha((a.panel.MODE if name == "panel" else a.pair.MODE).encode())

        def download(self, name):
            assert (owner.root / ("capture" if name == "panel" else "pair")).is_file()
            steps.append("download " + name)
            if stop == "transfer":
                return b"cut"
            return (a.panel.MODE if name == "panel" else a.pair.MODE).encode()

        def allow_pair(self, tip):
            steps.append("allow")

        @contextlib.contextmanager
        def journal(self, name):
            yield
            assert steps[-1] == name

        def grade(self, name):
            return contextlib.nullcontext()

    monkeypatch.setattr(a, "package", lambda *args: b"fixture")
    monkeypatch.setattr(a.panel, "_bound", lambda *args: None)

    def grade(path, digest, bundle, previous, **kwargs):
        report = _scores(a.panel.MODE, 10 if stop == "veto" else 9)
        return {
            **report,
            "version": a.panel.VERSION,
            "manifest": a.PIN,
            "diagnostics": a.panel._diagnostics(report["comparisons"]),
        }

    monkeypatch.setattr(a.panel, "verify", grade)
    monkeypatch.setattr(a, "_j16", lambda *args: _scores(a.pair.MODE))
    paths = {"bundle": owner.root, "previous": owner.root, "paired": None}

    def call():
        return a.screen(Link(), **settings, **paths, checkpoint=checkpoint)

    if stop in ("veto", "both"):
        verdict = call()
        assert verdict["isolated_pass"] == (stop == "both")
        assert verdict["g2"] is verdict["serving_authorized"] is False
        assert owner.replay(**paths) == verdict
        archive = owner.observed / "panel.zip"
        data = archive.read_bytes()
        archive.write_bytes(data + b"x")
        with pytest.raises(ValueError, match="changed transfer"):
            owner.replay(**paths)
        archive.write_bytes(data)
        (owner.observed / "capture.json").write_bytes(b"{}")
        with pytest.raises(ValueError):
            owner.replay(**paths)
    else:
        with pytest.raises(ValueError):
            call()
        with pytest.raises(ValueError):
            owner.replay(**paths)
    full = [
        "upload",
        "begin",
        "start panel",
        "capture",
        "download panel",
        "review",
        "allow",
        "start pair",
        "pair",
        "download pair",
        "complete",
    ]
    last = {"veto": "review", "both": "complete", "transfer": "download panel"}.get(
        stop, stop
    )
    assert steps == full[: full.index(last) + 1]
    with pytest.raises(FileExistsError):
        call()


@pytest.mark.parametrize("issue", ["binding", "card", "raw", "valid"])
def test_j16_cannot_be_spliced_from_another_study_or_host(monkeypatch, tmp_path, issue):
    path = tmp_path / "raw.zip"
    pin = sha(b"j8 session")
    with zipfile.ZipFile(path, "x") as z:
        z.writestr("receipt.json", json.dumps({"j8_session": pin}, sort_keys=True))
    digest = sha(path.read_bytes())
    proof = _scores(a.pair.MODE)
    proof["comparisons"] = {298: {a.pair.MODE: proof["comparisons"]}}
    proof["receipt"] = digest
    monkeypatch.setattr(a.pair, "verify", lambda *a, **kw: proof)
    if issue == "valid":
        assert a._passed(
            a._j16(path, digest, tmp_path, pin, proof["hardware"]), a.pair.MODE, 18
        )
        return
    if issue == "raw":
        proof["receipt"] = digest = sha(b"other")
    with pytest.raises(ValueError):
        a._j16(
            path,
            digest,
            tmp_path,
            "a" * 64 if issue == "binding" else pin,
            {} if issue == "card" else proof["hardware"],
        )


def test_independent_directory_and_no_follow(tmp_path):
    settings = {
        "study": sha(b"x"),
        "observations": tmp_path / "obs",
        "state": tmp_path / "memory",
    }
    with pytest.raises(ValueError):
        Supervisor(tmp_path / "obs", **settings)
    bad = tmp_path / "alias"
    bad.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        Supervisor(bad, **settings)


@pytest.mark.parametrize("damage", ["missing", "symlink", "empty", "length"])
def test_supervisor_does_not_ignore_lost_or_substituted_archive(
    tmp_path, damage, monkeypatch
):
    received = tmp_path / "panel.zip"
    pin = sha(b"archive")
    if damage == "symlink":
        same = tmp_path / "same"
        same.write_bytes(b"archive")
        received.symlink_to(same)
    if damage == "empty":
        received.write_bytes(b"")
    if damage == "length":
        received.write_bytes(b"archive")
        monkeypatch.setattr(a, "LIMIT", 6)
    with pytest.raises(ValueError, match="transfer archive"):
        a._check_transfer(received, pin)


def test_embedded_j16_checks_lease_device_before_any_work(monkeypatch, tmp_path):
    import runpy
    import sys

    path = tmp_path / "profile_pair_panel.py"
    path.write_bytes(a._pair_reader())
    monkeypatch.setitem(sys.modules, "profile_panel_worker", a.panel.frames)
    reader = runpy.run_path(str(path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["reader", a.profile_trial.PAIR_BUILD, sha(b"session"), sha(b"expected")],
    )
    monkeypatch.setitem(reader["run"].__globals__, "_inputs", lambda *args: ({}, b""))
    monkeypatch.setattr(
        a.panel.frames, "hardware", lambda: {"device_sha256": sha(b"replacement")}
    )
    monkeypatch.setattr(
        a.pair.subprocess,
        "run",
        lambda *a, **k: pytest.fail("launched J16 on another device"),
    )
    with pytest.raises(ValueError, match="changed J16 device"):
        reader["run"](a.profile_trial.PAIR_BUILD)
    assert not (tmp_path / "panel.zip").exists()
