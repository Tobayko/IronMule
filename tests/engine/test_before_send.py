"""Reproduce the reason to check the queue before the command, independently verify execution."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_dispatch_drain import _put, _run, _setup
from test_paired_watch import archive  # noqa: F401
from test_short_wave_watch import _candidate, _trial

from ironmule import ttft_policy
from ironmule._experience_store import sha
from lab.portable_gpu import paired_watch, profile_trial, profile_watch


def _evidence():
    return [p.read_bytes() for p in (profile_trial.TIMING, profile_trial.WAKE_RESULT, profile_trial.WAKE_WAVES)]


@pytest.mark.parametrize("index", range(3))
def test_admission_advice_requires_every_original_source(index):
    files = _evidence()
    assert profile_trial.before_advice(*files) == ttft_policy.BEFORE == profile_watch.BEFORE
    files[index] = files[index].replace(b"1", b"0", 1)
    with pytest.raises(ValueError):
        profile_trial.before_advice(*files)


def test_timing_without_repeatable_misses_does_not_nominate(monkeypatch):
    # Test the decision separately from the real digest checks above.
    files = _evidence()
    log = json.loads(files[0])
    clock = log["trials"][-1][1][-2][0]
    clock["first_us"] = clock["wake"]["sent_us"]
    changed = json.dumps(log).encode()
    monkeypatch.setattr(profile_trial, "sha", lambda raw: sha(files[0] if raw == changed else raw))
    assert profile_trial.before_advice(changed, *files[1:]) is None


@pytest.mark.parametrize("i", range(6))
def test_one_waiting_job_can_enter_before_send_without_gather(monkeypatch, i):
    # Only the first later submission time is known. Do not assume that
    # every other client was available at the time of this synthetic scan.
    event, = json.loads(_evidence()[0])["trials"][i // 2][i % 2][-2]
    s = _setup(monkeypatch)
    del s.plan["gather_map"]
    for k in range(event["depth"]):
        _put(s, str(k))
    initial = s._group_for(s._pending.get_nowait())
    assert len(initial) == event["depth"]
    _put(s, "join", event["first_us"])
    trace = _run(s, initial)["arrivals"]
    row, = trace["events"]
    assert s.backend.batch_calls == [[*map(str, range(event["depth"])), "join"]]
    assert not row["waited_us"] and not row["joined"] and not row["streamed"]
    assert row["drained"] == 1 and row["drain_gaps_us"] == [event["first_us"]]


def test_early_relaunch_blocked_and_wake_is_exclusive(monkeypatch, tmp_path):
    panel = tmp_path / "screening"
    panel.mkdir()
    (panel / "panel.zip").write_bytes(b"trial")
    (panel / "panel.json").write_bytes(b"fixture")
    monkeypatch.setattr(profile_trial, "BUILD", sha(b"fixture"))
    monkeypatch.setenv("IRONMULE_PROFILE_BEFORE", profile_trial.BEFORE)
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", profile_trial.SHORT_WAVE)
    args = SimpleNamespace(action="learn", state=tmp_path / "state")
    monkeypatch.setattr(profile_trial.time, "time_ns", lambda: profile_trial.BEFORE_AFTER_NS - 1)
    with pytest.raises(ValueError, match="premature pre-send"):
        profile_trial.bind(args, {"runtime": {}, "hardware": {}}, sha(b"trial"))
    monkeypatch.setattr(profile_trial.time, "time_ns", lambda: profile_trial.BEFORE_AFTER_NS + 1)
    monkeypatch.setenv("IRONMULE_PROFILE_WAKE", profile_trial.FIFO_WAKE)
    with pytest.raises(ValueError, match="premature pre-send"):
        profile_trial.bind(args, {"runtime": {}, "hardware": {}}, sha(b"trial"))


@pytest.fixture(scope="module")
def _cases():
    return {}


@pytest.fixture
def study(archive, _cases):  # noqa: F811
    if not _cases:
        _cases["source"] = _trial(archive, burst=1, before=True)
    data = deepcopy(_cases["source"])

    def update(order, *, copy=True, mixed=True):
        arm = _candidate(data, order)
        waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
        for state in [arm["before"], *(w["worker"] for w in waves), arm["after"]]:
            trace = state["arrivals"]
            for i, row in enumerate(trace["events"], start=trace["groups"] - len(trace["events"])):
                count = int((i == 3 and copy) or (i == 15 and mixed))
                if i in (3, 15):
                    row.update(depth=row["depth"] + row["drained"] - count, drained=count,
                               drain_gaps_us=[400] * count, first_us=400 if count or row["streamed"] else None)
            trace["drained"] = int(trace["groups"] > 3 and copy) + int(trace["groups"] > 15 and mixed)
    update(0)
    update(1)
    return data, update


def test_replayed_search_preserves_g1_and_checks_pre_send_gains(study):
    data, _ = study
    rows = data["screen"]["rows"]
    assert sum(r["plan"] == data["screen"]["baseline"] for r in rows) == 2
    for row in rows:
        p = row["plan"]
        assert p["gather"] == p["ordered"] == 0
        assert p["burst"] == int(p != data["screen"]["baseline"])
    result = paired_watch.judge(data)
    assert result["status"] == "passed", result
    for order in result["rounds"]:
        assert order["before_joins"] == [0, 0, 1] + [0]*11 + [1, 0]
        assert order["extra_pair_capacity"] == [0, 0, 1] + [0]*11


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("key", ["mixed", "copy"])
def test_watcher_cannot_promote_an_unused_pre_send_plan(study, order, key):
    data, update = study
    update(order, **{key: False})
    result = paired_watch.judge(data)
    assert result["status"] == "veto", result
    assert any("pre-send" in r for r in result["reasons"])


@pytest.mark.parametrize("pin", profile_trial.PREVIOUS_WAKE + profile_trial.PREVIOUS_SHORT)
def test_wake_or_short_panel_cannot_qualify_new_card(study, pin):
    data, _ = study
    s = data["scope"]
    proof = s["runtime"]["profile_mmq"]
    proof["panel"] = pin
    with pytest.raises(ValueError):
        profile_trial.validate(proof, s["hardware"], short=True, before=True)
    with pytest.raises(ValueError):
        profile_watch.assigned(s)


@pytest.mark.parametrize("field", ["scope", "screen", "champion"])
def test_bound_decision_required_in_controls_and_candidate(study, field):
    data, _ = study
    obj = data[field]
    del obj.get("runtime", obj)["before_send"]
    assert paired_watch.judge(data)["status"] != "passed"
