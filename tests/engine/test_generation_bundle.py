"""Exercise transfer boundaries with generated evidence. No device or service is used."""
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from test_generation_history import _comparison
from test_paired_watch import archive  # noqa: F401

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    generation_records,
    generations,
    paired_watch,
    reduction_session,
    verify_generations,
)
from lab.portable_gpu import (
    generation_bundle as bundle,
)
from lab.portable_gpu import (
    generation_history as journal,
)


def _trial(root, template):
    folder = root / "1"
    folder.mkdir(parents=True)
    memory = Memory(root / "experience")
    base = {k: v for k, v in template["scope"].items() if k not in {"shape", "binary", "generated_sha256"}}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    h = journal.load(memory, base)
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    binary = {**origin, "libggml-cuda.so": "b"*64}
    data, source, canary = _comparison(template, base, h, [128, 16], binary, 100, 85, origin)
    verdict = reduction_session.watch(data)
    assert verdict["passed"]
    grid = {"timings": [], "oracle": journal.ORACLE}
    calibration = memory.append(journal.CALIBRATION, base, dict(grid, binary=origin))
    model = {"shape": data["scope"]["shape"], "parent": None, "watcher": verdict["learning"],
             "calibration": calibration, "training_rows": 90}
    proposal = memory.append(journal.PROPOSAL, base, model, dependencies=[calibration])
    journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict, canary, .5)
    status = generations._status(journal.load(memory, base))
    (root / "status.json").write_bytes(encode(status))
    values = {"before": generations._status(h), "after": status, "calibration": grid, "model": model,
              "verification": grid, "scope": data["scope"], "canary": canary, "archive": data, "verdict": verdict}
    for i, period in enumerate(data["rounds"]):
        for arm in period["arms"]:
            values[f"{i}-{arm['name']}"] = arm
    for name, obj in values.items():
        (folder / f"{name}.json").write_bytes(encode(obj))
    (folder / "generated.cu").write_bytes(source)
    memory.export(folder / "experience.zip")
    return memory


def test_portable_replay_only_and_no_unrelated_journal_rows(archive, tmp_path):  # noqa: F811
    root, transport, received = (tmp_path / p for p in ("run", "bundle.zip", "copy"))
    memory = _trial(root, archive)
    (root / "1/server.log").write_text("private log")
    digest = bundle.pack(root, transport)
    assert digest == sha(transport.read_bytes())
    assert stat.S_IMODE(transport.stat().st_mode) == 0o600
    with ZipFile(transport) as z:
        names = set(z.namelist())
        assert names == {"status.json", "1/canary.json", "1/experience.zip", *("1/"+n for n in bundle._REQUIRED)}
        assert not any(b"private log" in z.read(name) for name in names)
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.unpack(transport, received, "0"*64)
    assert not received.exists()
    report = bundle.unpack(transport, received, digest)
    assert report["answers"] == 636 and report["import_authorized"] is False
    assert {str(p.relative_to(received)) for p in received.rglob("*") if p.is_file()} == names
    with pytest.raises(FileExistsError):
        bundle.unpack(transport, received, digest)
    # Even a new externally supplied checksum cannot make a modified HTTP arm replay successfully.
    changed = tmp_path / "changed.zip"
    with ZipFile(transport) as src, ZipFile(changed, "x") as dst:
        for entry in src.infolist():
            dst.writestr(entry, b"{}" if entry.filename == "1/0-AA.json" else src.read(entry))
    with pytest.raises(ValueError, match="arm archive mismatch"):
        bundle.unpack(changed, tmp_path / "bad", sha(changed.read_bytes()))
    assert not (tmp_path / "bad").exists()
    # An already valid report cannot carry optional layout data from a different run.
    unexpected = tmp_path / "unexpected.zip"
    with ZipFile(transport) as src, ZipFile(unexpected, "x") as dst:
        for entry in src.infolist():
            dst.writestr(entry, src.read(entry))
        extra = ZipInfo("1/layout.cuh")
        extra.external_attr = (stat.S_IFREG | 0o600) << 16
        dst.writestr(extra, b"extra", compress_type=ZIP_DEFLATED)
    with pytest.raises(ValueError, match="inventory"):
        bundle.unpack(unexpected, tmp_path / "bad", sha(unexpected.read_bytes()))
    assert not (tmp_path / "bad").exists()
    memory.append("unrelated", {}, {})
    memory.export(root / "1/experience.zip")
    with pytest.raises(ValueError, match="unrelated journal"):
        bundle.pack(root, tmp_path / "leak.zip")
    assert not (tmp_path / "leak.zip").exists()


def test_layout_transfer_carries_large_arrays_only_once(tmp_path, monkeypatch):
    # Isolate inventory and archive limits. The real CPU replay is exercised above.
    root = tmp_path / "source"
    root.mkdir()
    (root / "status.json").write_text("{}")
    db = Memory(root / "experience")
    for trial in ("9", "10"):
        folder = root / trial
        folder.mkdir()
        files = {"trial.json": b"trial", "reduction.cu": b"reduction"}
        for name in bundle._REQUIRED:
            (folder / name).write_text("{}")
        if trial == "10":
            for name in bundle._STRATEGY | bundle._LAYOUT:
                (folder / name).write_text("{}")
            files["layout.cuh"] = b"layout"
            (folder / "scope.json").write_text('{"strategy":{"layout":{}}}')
            cid = db.append(bundle.layout_check.KIND, {}, {}, artifacts={
                "host.f32": b"x"*14647296, "device.f32": b"y"*14647296})
            (folder / "layout-test.json").write_bytes(encode({"event": cid}))
        grid = db.append(journal.CALIBRATION, {}, {"id": trial})
        proposal = db.append(journal.PROPOSAL, {}, {"calibration": grid})
        key = db.append(champion_store.DECISION, {}, {"proposal": proposal}, artifacts=files)
        (folder / "model.json").write_bytes(encode({"calibration": grid}))
        (folder / "after.json").write_bytes(encode({"event": key}))
        (folder / "verdict.json").write_text('{"passed":false}')
        db.export(folder / "experience.zip")
    seen = []
    monkeypatch.setattr(bundle.verify_generations, "verify", lambda p: seen.append(p))
    digest = bundle.pack(root, tmp_path / "study.zip")
    copy = tmp_path / "received"
    bundle.unpack(tmp_path / "study.zip", copy, digest)
    assert len(seen) == 2 and all(p not in (root, copy) for p in seen)
    assert sorted(copy.rglob("experience.zip")) == [copy / "10/experience.zip"]
    assert (copy / "10/experience.zip").stat().st_size > 29_294_592
    assert (copy / "10/layout.cuh").exists() and (copy / "10/layout-test.json").exists()
    assert not (copy / "9/layout.cuh").exists()
    (root / "10/layout.cuh").unlink()
    (root / "10/layout.cuh").symlink_to(root / "experience/experience.key")
    with pytest.raises(ValueError, match="symlink"):
        bundle.pack(root, tmp_path / "leak.zip")
    assert not (tmp_path / "leak.zip").exists()


@pytest.mark.parametrize("defect", ["../escape", "/file", "01/scope.json", "1/../x", "1/experience.key",
                                     "1/build.log", "link", "duplicate", "oversize", "corrupt"])
def test_bad_member_cannot_reach_replay(tmp_path, monkeypatch, defect):
    monkeypatch.setattr(bundle.verify_generations, "verify", lambda _: pytest.fail("unsafe replay"))
    source = tmp_path / "attack.zip"
    target = tmp_path / "target"
    with ZipFile(source, "x") as z:
        member = ZipInfo("status.json" if defect in {"link", "duplicate", "oversize", "corrupt"} else defect)
        member.external_attr = ((stat.S_IFLNK if defect == "link" else stat.S_IFREG) | 0o600) << 16
        z.writestr(member, b"evidence", compress_type=ZIP_DEFLATED)
        if defect == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                z.writestr(member, b"again", compress_type=ZIP_DEFLATED)
    if defect == "oversize":
        monkeypatch.setattr(bundle, "_MAX_TOTAL", 7)
    if defect == "corrupt":
        source.write_bytes(source.read_bytes()[:-14])
    message = {"link": "unsafe", "oversize": "oversized", "duplicate": "duplicate", "corrupt": "invalid"}
    with pytest.raises(ValueError, match=message.get(defect, "unexpected evidence path")):
        bundle.unpack(source, target, sha(source.read_bytes()))
    assert not target.exists() and not (tmp_path / "escape").exists()


def test_historical_records_are_recomputed_without_local_authority(archive, tmp_path):  # noqa: F811
    root = tmp_path / "study"
    local = _trial(root, archive)
    expected = generation_records.report(local)["records"]
    digest = bundle.pack(root, tmp_path / "bundle.zip")
    received = tmp_path / "received"
    plain = bundle.unpack(tmp_path / "bundle.zip", received, digest)
    assert "historical_records" not in plain
    (received / "records.json").write_bytes(b'{"records": ["untrusted"]}')
    replay = verify_generations.verify(received, records=True)
    assert expected and replay.pop("historical_records") == expected
    assert replay == plain and not replay["import_authorized"]
    assert not (received / "experience").exists()
    (received / "1/verdict.json").write_bytes(b'{"passed": true}')
    with pytest.raises(ValueError, match="watcher mismatch"):
        verify_generations.verify(received, records=True)
