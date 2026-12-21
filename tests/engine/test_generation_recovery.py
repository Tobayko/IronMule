"""Real process exits around local Dream commits. All device and HTTP numbers are synthetic."""
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from test_generation_history import _comparison
from test_paired_watch import archive

from ironmule import dream, reduce_codegen, reduction_policy
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    cuda_dream,
    generation_build,
    generation_bundle,
    generation_history,
    generation_records,
    generation_recovery,
    generations,
    paired_watch,
    reduction_build,
    verify_generations,
)

pytestmark = pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library unavailable")
MODULE = "lab.portable_gpu.generation_recovery"


def _scope(device=None):
    data = archive.__wrapped__()
    base = {k: v for k, v in data["scope"].items() if k not in ("binary", "generated_sha256")}
    if device:
        base["hardware"]["device_sha256"] = device
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2, trial_proof=generation_recovery.VERSION)
    return base


def _worker(root, stop, verdict, device):
    """Run the real controller and independent watcher with an isolated test workload."""
    base = _scope(device)
    images, receipts = {}, []
    args = SimpleNamespace(state=root, action="learn", rounds=1, jobs=1, continuous=False,
                           bindings=root, build=root, seed_evidence=None)
    if stop.startswith("rollback"):
        args.action = "rollback"
    memory = Memory(root / "experience")
    timings = [{"threads": t, "parts": p, "rows": w, "us": float(w)}
               for t, p in reduction_policy.ARMS for w in reduction_policy.WIDTHS]

    def build(tree, build, shape, jobs, log):
        if stop == "resume":
            raise AssertionError("recovery launched a new compilation")
        code = reduce_codegen.generate([shape], default=shape) if shape else reduce_codegen.generate()
        images.update(dict.fromkeys(paired_watch.NATIVE.values(), sha(code)))
        return code

    def measure(args, folder, scope, identity, *, comparison):
        assert scope == identity()
        if stop == "failed":
            raise RuntimeError("controlled worker loss")
        h = generation_history.load(memory, base)
        data, _, receipt = _comparison(archive.__wrapped__(), base, h, scope["shape"], scope["binary"],
                                       100, 85 if verdict == "passed" else 105, comparison.get("origin_binary"))
        receipts.append(receipt)
        for i, period in enumerate(data["rounds"]):
            for arm in period["arms"]:
                cuda_dream._write(folder / f"{i}-{arm['name']}.json", arm)
        if stop == "changed":
            path = folder / "verification.json"
            receipt = json.loads(path.read_bytes())
            receipt["timings"][0]["us"] += 1
            path.write_bytes(encode(receipt))
        return data

    @contextmanager
    def checked(*args):
        yield "synthetic", receipts.pop()

    original_write, original_move = champion_store._atomic, generation_recovery._move

    def write(path, value):
        original_write(path, value)
        if path.suffix == ".seal" and stop == "rollback-sealed":
            os._exit(86)
        if path.suffix == ".revision" and value["pending"] and stop == "rollback-prepared":
            os._exit(87)
        if path.suffix == ".json" and stop == "rollback-swapped":
            os._exit(88)
        if path.suffix == ".revision" and value["pending"] and stop == "prepared":
            os._exit(81)
        if path.suffix == ".json" and value["state"]["revision"] and stop == "swapped":
            os._exit(82)

    def move(source, target):
        original_move(source, target)
        if stop == "after" and target.name == "after.json":
            os._exit(84)
        if stop == "export" and target.name == "experience.zip":
            os._exit(85)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generations, "binding", lambda _: base)
        patch.setattr(cuda_dream, "_binary", lambda _: dict(images))
        patch.setattr(generation_build, "freeze", lambda *a: None)
        patch.setattr(reduction_build, "build", build)
        patch.setattr(reduction_build, "probe", lambda *a: {"oracle": generation_history.ORACLE, "timings": timings})
        patch.setattr(cuda_dream, "_measure", measure)
        patch.setattr(generations, "_checked", checked)
        patch.setattr(champion_store, "_atomic", write)
        patch.setattr(generation_recovery, "_move", move)
        if stop == "committed":
            patch.setattr(generation_recovery, "finish", lambda *args: os._exit(83))
        assert generations.run(args) == 0


def _process(root, stop=None, outcome="passed", *, status=0, destination=None, device=""):
    project = Path(__file__).resolve().parents[2]
    env = {"PATH": os.defpath, "PYTHONPATH": str(project), "CUDA_VISIBLE_DEVICES": "-1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-m", MODULE, str(root)]
    if destination is not None:
        command.extend(["--bundle", str(destination)])
    if stop:
        command = [sys.executable, str(Path(__file__).resolve()), str(root), stop, outcome, device]
    run = subprocess.run(command, env=env, cwd=root, capture_output=True, timeout=60, check=False)
    assert run.returncode == status, run.stderr.decode()[-1200:]
    return run


def _export(root, expected, trials=1):
    memory = Memory(root / "experience")
    h = generation_history.load(memory, _scope())
    assert h.state.generation == expected and h.state.revision == trials
    cuda_dream._write(root / "status.json", generations._status(h))
    digest = generation_bundle.pack(root, root / "study.zip")
    with ZipFile(root / "study.zip") as z:
        assert not any(n.endswith((".entry", ".revision", ".key")) for n in z.namelist())
    report = generation_bundle.unpack(root / "study.zip", root / "replay", digest)
    assert report["answers"] == trials*636 and report["reported_winner"] == h.state.active
    assert report["promotions"] == expected and report["import_authorized"] is False
    return report


@pytest.mark.parametrize(("stop", "code", "outcome"), [
    ("swapped", 82, "passed"), ("committed", 83, "veto"), ("after", 84, "passed"), ("export", 85, "passed")
])
def test_restart_replays_exact_decision_without_another_measurement(tmp_path, stop, code, outcome):
    _process(tmp_path, stop, outcome, status=code)
    pending, = tmp_path.glob("pending-*")
    hashes = {p.name: sha(p.read_bytes()) for p in pending.iterdir()}
    memory = Memory(tmp_path / "experience")
    before = memory.verify()
    with pytest.raises(ValueError, match="pending"):
        generation_bundle.pack(tmp_path, tmp_path / "premature.zip")
    assert not (tmp_path / "premature.zip").exists()
    _process(tmp_path, "resume")
    assert not pending.exists() and memory.verify() == before
    assert json.loads(_process(tmp_path).stdout) == {"result": "clean"}
    folder = tmp_path / pending.name.removeprefix("pending-")
    assert all(sha((folder / name).read_bytes()) == digest for name, digest in hashes.items())
    result = _export(tmp_path, int(outcome == "passed"))
    assert result["trials"][0]["status"] == outcome


def test_uncommitted_append_stays_private_and_does_not_pollute_next_export(tmp_path):
    _process(tmp_path, "prepared", status=81)
    memory = Memory(tmp_path / "experience")
    prior = list(memory.entries())
    assert prior[-1]["payload"]["passed"] is True
    assert generation_records.report(memory) == {"chain": [], "records": []}
    result = json.loads(_process(tmp_path).stdout)
    assert result["result"] == "interrupted" and result["revision"] == 0 and result["active"] is None
    assert list(memory.entries()) == prior
    archived = tmp_path / ("interrupted-" + result["trial"])
    assert (archived / "archive.json").is_file() and not (archived / "after.json").exists()
    _process(tmp_path, "normal")
    assert list(memory.entries())[:len(prior)] == prior
    report = _export(tmp_path, 1)
    assert report["reported_winner"] != prior[-1]["id"]
    with ZipFile(next((tmp_path / "replay").glob("*/experience.zip"))) as z:
        ids = {e["id"] for e in json.loads(z.read("manifest.json"))["entries"]}
        assert ids.isdisjoint(r["id"] for r in prior)
    assert len(generation_records.report(memory)["chain"]) == 1


def test_veto_after_promotion_reopens_parent_and_teaches_watcher_once(tmp_path):
    _process(tmp_path, "normal")
    memory = Memory(tmp_path / "experience")
    first = generation_history.load(memory, _scope())
    _process(tmp_path, "committed", "veto", status=83)
    result = json.loads(_process(tmp_path).stdout)
    assert result["result"] == "recovered" and result["active"] == first.state.active
    assert result["revision"] == 2 and result["generation"] == 1
    assert json.loads(_process(tmp_path).stdout) == {"result": "clean"}
    h = generation_history.load(memory, _scope())
    assert h.champion == first.champion and h.origin == first.origin
    assert [row["status"] for row in h.watch] == ["passed", "veto"]
    assert h.watch[-1]["champion"] == first.state.active
    assert generations._status(h)["learning"]["minimum_gain"] > generations._status(first)["learning"]["minimum_gain"]
    report = _export(tmp_path, 1, trials=2)
    assert report["trials"][-1]["parent"] == report["reported_winner"] == first.state.active
    records = generation_records.report(memory)["records"]
    assert [r["parent"] for r in records] == [None, first.state.active]


def test_hardware_switch_preserves_each_committed_branch_and_exports_only_its_evidence(tmp_path):
    memory = Memory(tmp_path / "experience")
    a, b = "a"*64, "b"*64
    _process(tmp_path, "normal", device=a)
    parent = generation_history.load(memory, _scope(a))
    assert parent.state.generation == 1
    _process(tmp_path, "committed", device=b, status=83)
    for device, depth in ((b, 1), (a, 2)):
        if device == a:
            assert generation_history.load(memory, _scope(a)) == parent
            _process(tmp_path, "committed", device=a, status=83)
        dest = tmp_path / f"device-{depth}.zip"
        result = json.loads(_process(tmp_path, destination=dest).stdout)
        assert result["generation"] == depth and result["result"] == "recovered"
        h = generation_history.load(memory, _scope(device))
        assert result["event"] == h.state.active
        study = tmp_path / f"device-{depth}"
        report = generation_bundle.unpack(dest, study, result["bundle_sha256"])
        assert report["answers"] == depth*636 and report["promotions"] == depth
        assert report["reported_winner"] == h.state.active and not report["import_authorized"]
        assert all(json.loads(p.read_bytes())["hardware"]["device_sha256"] == device
                   for p in study.glob("*/scope.json"))
        assert report["trials"][-1]["parent"] == (parent.state.active if device == a else None)
    assert len(generation_records.report(memory)["chain"]) == 3
    assert generation_history.load(memory, _scope(b)).state.generation == 1


def test_recovery_rejects_tampering_missing_raw_inputs_and_wrong_device(tmp_path):
    _process(tmp_path, "committed", status=83)
    folder, = tmp_path.glob("pending-*")
    memory = Memory(tmp_path / "experience")
    before = memory.verify()
    for name in ("0-AA.json", "verification.json", "canary.json", "before.json", ".entry"):
        p = folder / name
        raw = p.read_bytes()
        data = json.loads(raw)
        if name == "verification.json":
            data["timings"][0]["us"] += 1
        elif name == "before.json":
            data["revision"] = False
        else:
            data = {}
        p.write_bytes(encode(data))
        with pytest.raises((ValueError, KeyError)):
            generation_recovery.resume(tmp_path, memory)
        assert p.read_bytes() == encode(data)
        p.write_bytes(raw)
    canary = folder / "canary.json"
    hidden = canary.rename(folder / "saved")
    with pytest.raises(FileNotFoundError):
        generation_recovery.resume(tmp_path, memory)
    canary.symlink_to(hidden)
    with pytest.raises(ValueError, match="symlink"):
        generation_recovery.resume(tmp_path, memory)
    canary.unlink()
    hidden.rename(canary)
    with pytest.raises(ValueError, match="another runtime"):
        generation_recovery.resume(tmp_path, memory, dict(_scope(), hardware={"gpu": "other"}))
    (tmp_path / "pending-9").mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        generation_recovery.resume(tmp_path, memory)
    assert memory.verify() == before and not (folder / "after.json").exists()
    assert not (folder / "experience.zip").exists()


def test_recovery_refuses_existing_inconsistent_completion_and_concurrent_writer(tmp_path):
    _process(tmp_path, "export", status=85)
    folder, = tmp_path.glob("pending-*")
    memory = Memory(tmp_path / "experience")
    with (tmp_path / "dream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert b"BlockingIOError" in _process(tmp_path, status=1).stderr
    after = folder / "after.json"
    raw = after.read_bytes()
    after.write_bytes(encode(dict(json.loads(raw), generation=True)))
    with pytest.raises(ValueError, match="existing completion"):
        generation_recovery.resume(tmp_path, memory)
    after.write_bytes(raw)
    existing = folder / "experience.zip"
    existing.write_bytes(existing.read_bytes() + b"not part of the archive")
    with pytest.raises(ValueError, match="existing journal"):
        generation_recovery.resume(tmp_path, memory)
    empty = Memory(tmp_path / "foreign")
    empty.export(folder / "experience.zip")
    original = (folder / "experience.zip").read_bytes()
    with pytest.raises(ValueError, match="existing journal"):
        generation_recovery.resume(tmp_path, memory)
    assert (folder / "experience.zip").read_bytes() == original and folder.is_dir()


@pytest.mark.parametrize("event", ["rollback", "failed"])
def test_local_continuation_after_discontinuity_does_not_authorize_a_bundle(tmp_path, event):
    if event == "rollback":
        _process(tmp_path, "normal")
        _process(tmp_path, "committed", status=83)
        _process(tmp_path, "rollback")
        assert not list(tmp_path.glob("pending-*"))
        assert len([d for d in tmp_path.iterdir() if d.name.isdigit()]) == 2
        revision, generation = 3, 1
    else:
        assert b"controlled worker loss" in _process(tmp_path, "failed", status=1).stderr
        assert json.loads(_process(tmp_path).stdout)["result"] == "failed"
        revision, generation = 1, 0
    memory = Memory(tmp_path / "experience")
    h = generation_history.load(memory, _scope())
    assert (h.state.revision, h.state.generation) == (revision, generation)
    _process(tmp_path, "committed", status=83)
    result = json.loads(_process(tmp_path).stdout)
    assert result["result"] == "recovered-local"
    assert (result["revision"], result["generation"]) == (revision + 1, generation + 1)
    assert not list(tmp_path.glob("pending-*"))
    with pytest.raises(ValueError, match="discontinuous"):
        generation_recovery.pack_local(tmp_path, memory, tmp_path / "invalid.zip")
    assert not (tmp_path / "invalid.zip").exists()


@pytest.mark.parametrize(("stop", "code"), [("rollback-sealed", 86), ("rollback-prepared", 87)])
def test_sealed_rollback_retry_is_exact_and_never_reactivates_revoked_worker(tmp_path, stop, code):
    from lab.portable_gpu import reduction_session

    _process(tmp_path, "normal")
    memory = Memory(tmp_path / "experience")
    parent = generation_history.load(memory, _scope())
    _process(tmp_path, "normal")
    winner = generation_history.load(memory, _scope())
    _process(tmp_path, stop, status=code)
    original = list(memory.entries())
    with pytest.raises(ValueError, match="withdrawn"):
        champion_store.load(memory, _scope())
    seal, = memory.root.glob("withdrawn-*.seal")
    raw = seal.read_bytes()
    changed = json.loads(raw)
    changed["request"]["at_ns"] += 1
    seal.write_bytes(encode(changed))
    assert b"unauthenticated withdrawal" in _process(tmp_path, "rollback", status=1).stderr
    assert list(memory.entries()) == original
    with pytest.raises(ValueError, match="withdrawn"):
        champion_store.load(memory, _scope())
    seal.write_bytes(raw)
    _process(tmp_path, "rollback")
    h = generation_history.load(memory, _scope())
    assert h.state.revision == 3 and h.state.generation == 1 and h.state.active == parent.state.active
    assert h.champion == parent.champion and h.origin == parent.origin
    assert h.decisions[h.state.event]["at_ns"] == json.loads(raw)["request"]["at_ns"]
    assert [row["status"] for row in h.watch] == ["passed", "passed", "revoked"]
    assert reduction_session.withdrawn(memory, _scope(), winner.state.active)
    assert not generation_history.resume_withdrawal(memory, _scope())
    assert list(memory.entries())[:len(original)] == original
    if code == 87:
        assert list(memory.entries()) == original and original[-1]["id"] == h.state.event


@pytest.mark.parametrize("limit", ["_MAX_JOURNAL", "_MAX_TOTAL"])
def test_transfer_limit_cannot_block_local_restart_or_be_bypassed(tmp_path, monkeypatch, limit):
    _process(tmp_path, "export", status=85)
    memory = Memory(tmp_path / "experience")
    expected = generation_history.load(memory, _scope())
    monkeypatch.setattr(generation_bundle, limit, 1024)
    result = generation_recovery.resume(tmp_path, memory)
    assert result["result"] == "recovered-local" and not list(tmp_path.glob("pending-*"))
    assert generation_history.load(memory, _scope()) == expected
    with pytest.raises(ValueError, match="oversized"):
        generation_recovery.pack_local(tmp_path, memory, tmp_path / "invalid.zip")
    assert not (tmp_path / "invalid.zip").exists()


def test_immediate_rollback_retry_after_swap_does_not_withdraw_the_parent(tmp_path):
    _process(tmp_path, "normal")
    memory = Memory(tmp_path / "experience")
    parent = generation_history.load(memory, _scope())
    _process(tmp_path, "normal")
    _process(tmp_path, "rollback-swapped", status=88)
    prior = list(memory.entries())
    _process(tmp_path, "rollback")
    assert list(memory.entries()) == prior
    h = generation_history.load(memory, _scope())
    assert h.state.revision == 3 and h.state.generation == 1 and h.state.active == parent.state.active
    assert h.champion == parent.champion and h.origin == parent.origin
    assert len(list(memory.root.glob("withdrawn-*.seal"))) == 1


def test_cpu_publication_preserves_existing_operator_status_and_rejects_extra_data(tmp_path):
    _process(tmp_path, "committed", status=83)
    status = tmp_path / "status.json"
    status.write_bytes(b"operator status")
    dest = tmp_path / "recovered.zip"
    report = json.loads(_process(tmp_path, destination=dest).stdout)
    assert report["result"] == "recovered" and sha(dest.read_bytes()) == report["bundle_sha256"]
    assert status.read_bytes() == b"operator status"
    assert b"FileExistsError" in _process(tmp_path, destination=dest, status=1).stderr
    assert report["bundle_sha256"] == sha(dest.read_bytes())
    replay = tmp_path / "portable"
    result = generation_bundle.unpack(dest, replay, report["bundle_sha256"])
    assert result["answers"] == 636 and not result["import_authorized"]
    for path in (replay / "status.json", next(replay.glob("*/after.json"))):
        raw = path.read_bytes()
        path.write_bytes(b'{"generation":99,' + raw[1:])
        with pytest.raises(ValueError, match="duplicate JSON key"):
            verify_generations.verify(replay)
        changed = json.loads(raw)
        changed["progress"]["extra"] = True
        path.write_bytes(encode(changed))
        with pytest.raises(ValueError, match="status|metadata"):
            generation_bundle.pack(replay, tmp_path / "unexpected.zip")
        path.write_bytes(raw)
    assert not (tmp_path / "unexpected.zip").exists()


def test_modified_specialization_timing_cannot_be_committed(tmp_path):
    run = _process(tmp_path, "changed", status=1)
    assert b"raw evidence differs from the measured input: verification.json" in run.stderr
    memory = Memory(tmp_path / "experience")
    assert not list(memory.entries(kind=champion_store.DECISION))
    assert champion_store.load(memory, _scope()).revision == 0


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
