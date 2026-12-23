"""Use real private decisions and startup checks with scripted worker telemetry on CPU."""
import copy
import json
import shutil
from contextlib import contextmanager
from itertools import pairwise
from types import SimpleNamespace
from urllib.error import URLError

import pytest
from test_generation_history import _comparison
from test_paired_watch import archive

from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    generation_build,
    generations,
    managed_worker,
    paired_watch,
    reduction_session,
    trial_worker,
)
from lab.portable_gpu import generation_history as journal


@pytest.fixture(scope="module")
def branch(tmp_path_factory):
    """Make G1, G2, then a veto. The last event and active winner must differ."""
    data = archive.__wrapped__()
    base = {k: v for k, v in data["scope"].items() if k not in ("binary", "generated_sha256")}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    memory = Memory(tmp_path_factory.mktemp("study") / "private")
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    calibration = memory.append(journal.CALIBRATION, base, {"timings": [], "binary": origin})
    snapshots = {}
    for level, (shape, digit, latency) in enumerate((([128, 16], "b", 85), ([256, 32], "c", 72),
                                                    ([512, 16], "d", 110)), start=1):
        history = journal.load(memory, base)
        binary = {**origin, "libggml-cuda.so": digit*64}
        trial, source, canary = _comparison(data, base, history, shape, binary, 100, latency, origin)
        if level == 1:
            snapshots[0] = trial["rounds"][0]["arms"][0]["before"]
        snapshots[level] = canary
        proposal = memory.append(journal.PROPOSAL, base, {
            "shape": shape, "parent": history.state.active, "calibration": calibration}, dependencies=[calibration])
        verdict = reduction_session.watch(trial)
        assert verdict["passed"] is (level != 3)
        journal.decide(memory, base, history, proposal, trial, source, journal.ORACLE, verdict, canary, .5)
    return memory.root, base, snapshots


@pytest.fixture
def service(branch, tmp_path, monkeypatch):
    root, base, snapshots = branch
    memory = Memory(shutil.copytree(root, tmp_path / "live"))
    args = SimpleNamespace(state=tmp_path, timeout=1, model=None, resume_parent=True)
    live = SimpleNamespace(args=args, memory=memory, base=base, initial=champion_store.load(memory, base),
                           starts=[], closed=[], warmups=[], events=[], bad_start=None)

    @contextmanager
    def worker(state, scope, model, directory, *, candidate, timeout):
        assert live.starts == live.closed
        level = champion_store.load(memory, base).generation
        live.starts.append(level)
        assert candidate is bool(level)
        live.url = f"http://127.0.0.1:{8000+level}"
        live.reading = copy.deepcopy(snapshots[level])
        before = dict(live.reading, requests={"completed": 0, "failed": 0, "cancelled": 0}, compact=0)
        if level == live.bad_start:
            live.reading["compact"] = 0
        live.boot = [before, live.reading]
        try:
            yield live.url
        finally:
            live.closed.append(level)

    def snapshot(url):
        assert url == live.url
        if live.boot:
            return live.boot.pop(0)
        event = live.events.pop(0)
        if isinstance(event, BaseException):
            raise event
        return dict(live.reading, **event)

    def tick(seconds):
        assert seconds == 10 and not live.boot
        if not live.events:
            raise KeyboardInterrupt

    monkeypatch.setattr(generations, "binding", lambda _: base)
    monkeypatch.setattr(generation_build, "worker", worker)
    monkeypatch.setattr(trial_worker, "snapshot", snapshot)
    monkeypatch.setattr(reduction_session, "warmup", lambda url, deadline, count: live.warmups.append(count))
    monkeypatch.setattr(managed_worker, "time", SimpleNamespace(sleep=tick))
    live.run = lambda: managed_worker.run(args, memory, base)
    return live


def test_health_loss_restarts_verified_parent_then_origin_and_stops(service, capsys):
    s = service
    s.events = [{"fallback": 1}, URLError(ConnectionRefusedError()), TimeoutError("original down")]
    with pytest.raises(TimeoutError, match="original down"):
        s.run()
    assert s.starts == s.closed == [2, 1, 0]
    assert s.warmups == [2, 2, 1]
    announced = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["url"] for row in announced] == [f"http://127.0.0.1:{port}" for port in (8002, 8001, 8000)]
    assert [row["revision"] for row in announced] == [3, 4, 5]
    h = journal.load(s.memory, s.base)
    assert h.state.generation == 0
    assert [row["active"] for row in announced] == [s.initial.active, h.decisions[s.initial.active]["parent"], None]
    for prior, after in pairwise(announced):
        transition = h.decisions[after["event"]]
        assert transition["reason"] == "managed_session" and transition["previous"] == prior["event"]
        assert reduction_session.withdrawn(s.memory, s.base, prior["active"])


def test_default_propagates_after_one_withdrawal(service):
    del service.args.resume_parent
    service.events = [{"requests": {"failed": 1}}]
    with pytest.raises(RuntimeError, match="unhealthy"):
        service.run()
    assert service.starts == service.closed == [2]
    assert champion_store.load(service.memory, service.base).generation == 1


def test_identity_change_and_failed_parent_canary_never_publish_untested_url(service, capsys):
    service.events = [{"native": {}}]
    service.bad_start = 1
    with pytest.raises(KeyboardInterrupt):
        service.run()
    assert service.starts == service.closed == [2, 1, 0]
    assert service.warmups == [2, 2, 1]
    announced = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["generation"] for row in announced] == [2, 0]
    assert [row["url"] for row in announced] == ["http://127.0.0.1:8002", "http://127.0.0.1:8000"]
    h = journal.load(service.memory, service.base)
    assert h.state.generation == 0 and h.decisions[h.state.event]["reason"] == "startup"


def test_parent_changes_after_readback_before_worker_start(service, monkeypatch):
    s = service
    s.events = [TimeoutError()]
    parent = managed_worker._parent

    def raced(memory, base, failed):
        expected = parent(memory, base, failed)
        journal.withdraw(memory, base, journal.load(memory, base), "operator")
        return expected

    monkeypatch.setattr(managed_worker, "_parent", raced)
    with pytest.raises(ValueError, match="parent changed"):
        s.run()
    assert s.starts == s.closed == [2]


def test_client_cancellation_and_interrupt_do_not_revoke(service):
    service.events = [{"requests": {"completed": 8, "cancelled": 1, "failed": 0}}]
    with pytest.raises(KeyboardInterrupt):
        service.run()
    assert not service.events and service.closed == [2]
    assert champion_store.load(service.memory, service.base) == service.initial


@pytest.mark.parametrize("fault", ["stdout", "disk", "resource", "receipt", "stale"])
def test_control_error_closes_without_withdrawal_or_retry(service, monkeypatch, fault):
    s = service
    s.events = [{"fallback": 1}]
    receipt = champion_store._receipt(champion_store._location(s.memory, s.base))
    saved = receipt.read_bytes()

    def publication(*args, **kwargs):
        if fault == "stdout":
            raise BrokenPipeError
        if fault == "receipt":
            receipt.write_bytes(b"broken")
        if fault == "stale":
            journal.withdraw(s.memory, s.base, journal.load(s.memory, s.base), "operator")

    if fault == "disk":
        s.events = [OSError("I/O error")]
    if fault == "resource":
        s.events = [URLError(OSError("no descriptors"))]
    monkeypatch.setattr(managed_worker, "print", publication, raising=False)
    with pytest.raises((OSError, ValueError)):
        s.run()
    assert s.starts == s.closed == [2]
    if fault == "receipt":
        receipt.write_bytes(saved)
    if fault == "stale":
        h = journal.load(s.memory, s.base)
        assert h.state.revision == 4 and h.decisions[h.state.event]["reason"] == "operator"
    else:
        assert champion_store.load(s.memory, s.base) == s.initial
        assert not list(s.memory.root.glob("withdrawn-*.seal"))


@pytest.mark.parametrize("fault", ["commit", "wrong reason", "no commit", "late failure"])
def test_unconfirmed_withdrawal_forbids_restart(service, monkeypatch, fault):
    s = service
    s.events = [ConnectionResetError()]
    withdraw = journal.withdraw

    def failure(memory, base, history, reason):
        if fault == "wrong reason":
            return withdraw(memory, base, history, "operator")
        if fault == "late failure":
            withdraw(memory, base, history, reason)
        if fault != "no commit":
            raise OSError("no space")

    monkeypatch.setattr(journal, "withdraw", failure)
    with pytest.raises((ValueError, OSError), match="unconfirmed|no space"):
        s.run()
    assert s.starts == s.closed == [2]


@pytest.mark.parametrize("change", [{"compact": 212}, {"prefill": {"enabled": False, "mode": "off"}},
                                    {"requests": {"failed": False, "completed": 9}}])
@pytest.mark.parametrize("receipt", ["column_canary", "prefix_canary"])
def test_startup_receipts_are_distinct_from_live_counters(branch, monkeypatch, change, receipt):
    root, base, readings = branch
    memory = Memory(root)
    state = champion_store.load(memory, base)
    initial = {**readings[2], receipt: [{"startup": True}]}
    normal = dict(readings[2], compact=250, requests={"failed": 0, "completed": 9, "cancelled": 1})
    snapshots = [normal, dict(normal, **change)]
    monkeypatch.setattr(trial_worker, "snapshot", lambda _: snapshots.pop(0))
    monkeypatch.setattr(managed_worker, "time", SimpleNamespace(sleep=lambda _: None))
    failure = managed_worker._monitor("synthetic", state, initial, memory, base)
    assert not snapshots and isinstance(failure, RuntimeError)
