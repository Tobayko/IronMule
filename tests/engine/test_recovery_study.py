"""Verify the journal and CLI boundary using an offline receipt-reader double."""
from argparse import Namespace
from copy import deepcopy

import pytest
from test_odd_policy import _profile

from ironmule import arrival_policy, experience, load_memory, wave_policy
from ironmule._experience_store import DB, encode, sha
from lab.portable_gpu import (
    generations,
    load_advice,
    odd_feedback,
    packet_history,
    recovery_study,
)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    prior, _ = _profile()
    for name in recovery_study._CONFLICTS:
        monkeypatch.delenv("IRONMULE_" + name, raising=False)
    base = {"model": "fixture", "workloads": ["a" * 64, "b" * 64], "gguf_sha256": "c" * 64,
            "hardware": {"cc": "8.6"}, "runtime": {"group_equal_prompts": True}}
    monkeypatch.setattr(generations.cuda_dream, "_scope", lambda _: deepcopy(base))
    study = {"scope": dict(base, runtime=prior["runtime"]), "transfers": {}}

    def write(name, data):
        (tmp_path / name).write_bytes(data)
        study["transfers"][name] = sha(data)

    for name in load_advice._BUNDLES:
        write(name, name.encode())
    progress = {"retry_at_ns": 200, "state": "cooldown", "blocked": True, "distinct_vetoes": 3}
    write("audit.json", encode({"restart": {"progress": progress}}))
    (tmp_path / "mixed.json").write_bytes(b"fixture")
    path = tmp_path / "measurement.json"
    path.write_bytes(encode(study))
    args = Namespace(prior_study=path, prior_sha256=sha(path.read_bytes()),
                     state=tmp_path / "local", action="learn")
    calls = []

    def exclusion(source, digest, root):
        calls.append(digest)
        assert source == path and digest == sha(path.read_bytes())
        advice = {"source": digest, "failed": 12, "attempts": 3, "split": 7}
        binding = {"source": digest, "task": load_memory._task(base)}
        experience.Memory(root / "load-advice").append(odd_feedback.KIND, binding,
                                                     {"advice": advice, "serving_authorized": False})
        return advice

    monkeypatch.setattr(odd_feedback, "derive", exclusion)
    monkeypatch.setattr(packet_history, "_proposal", lambda *args: dict(args[-1], pairs=2, packets=1))
    return args, base, calls


def test_resume_replays_receipts_once_per_process_and_never_resets_cooldown(inputs, monkeypatch):
    args, base, calls = inputs
    restart = deepcopy(args)
    monkeypatch.setattr(recovery_study.time, "time_ns", lambda: 199)
    with pytest.raises(ValueError, match="cooldown"):
        generations.binding(args)
    args.action = "status"
    first = generations.binding(args)
    args.action = "learn"
    monkeypatch.setattr(recovery_study.time, "time_ns", lambda: 200)
    assert generations.binding(args) == first
    assert calls == [args.prior_sha256]
    assert generations.binding(restart) == first
    assert calls == [args.prior_sha256]*2
    assert "odd_dispatch" not in first["runtime"]
    assert first["runtime"]["packet_advice"]["source"] == args.prior_sha256
    assert not arrival_policy.packet_dispatch(first, None)
    memory = experience.Memory(args.state / "review/load-advice")
    prior, decision = memory.entries()
    assert decision["dependencies"] == [prior["id"]]
    assert decision["payload"]["serving_authorized"] is False
    assert decision["kind"] == recovery_study.KIND
    # A different device must requalify with a different generation scope.
    base["hardware"]["device_sha256"] = "1" * 64
    updated = generations.binding(args)
    assert updated != first and "strategy" not in updated and "binary" not in updated
    assert not arrival_policy.packet_dispatch(updated, None)
    base["hardware"]["cc"] = "9.0"
    with pytest.raises(ValueError):
        generations.binding(args)


def test_ambiguous_pairing_history_allows_only_the_narrow_counterprobe(inputs, monkeypatch):
    args, _, _ = inputs
    monkeypatch.setattr(packet_history, "_proposal", lambda *args: None)
    current = generations.binding(args)
    runtime = current["runtime"]
    assert not {"packet_advice", "packet_dispatch", "odd_dispatch"}.intersection(runtime)
    assert runtime["narrow_advice"] == {"source": args.prior_sha256, "failed": 12, "attempts": 3, "split": 7}
    runtime["narrow_advice"]["failed"] = 11
    with pytest.raises(ValueError):
        wave_policy.stagger_enabled(current, None)


@pytest.mark.parametrize("name", ["measurement.json", "audit.json", "mixed.json", *load_advice._BUNDLES, DB])
def test_cached_replay_cannot_mask_changed_or_missing_input(inputs, name):
    args, _, _ = inputs
    generations.binding(args)
    path = args.state / "review/load-advice" / DB if name == DB else args.prior_study.parent / name
    path.rename(path.with_suffix(".missing"))
    with pytest.raises((ValueError, OSError, RuntimeError)):
        generations.binding(args)
    path.write_bytes(b"changed")
    with pytest.raises((ValueError, OSError, RuntimeError)):
        generations.binding(args)


@pytest.mark.parametrize("fault", ["wrong-task", "wrong-pin", "no-pin", "no-path", "override", "no-evidence"])
def test_binding_cannot_mix_manual_suggestions_or_unbound_studies(inputs, monkeypatch, fault):
    args, base, _ = inputs
    if fault == "wrong-task":
        base["workloads"].reverse()
    elif fault == "no-pin":
        args.prior_sha256 = None
    elif fault == "no-path":
        args.prior_study = None
    elif fault == "wrong-pin":
        args.prior_sha256 = "0"*64
    elif fault == "override":
        monkeypatch.setenv("IRONMULE_ODD_DISPATCH", wave_policy.ODD)
    else:
        monkeypatch.setattr(odd_feedback, "derive", lambda *args: None)
    with pytest.raises(ValueError):
        generations.binding(args)


def test_prewrite_timing_review_isolated_from_older_postwrite_rollback(inputs, monkeypatch):
    args, _, _ = inputs
    args.action = "status"
    old, current = deepcopy(args), deepcopy(args)
    with monkeypatch.context() as previous:
        previous.setattr(recovery_study, "KIND", "cuda.mixed.recovery.v1")
        assert "packet_advice" in generations.binding(old)["runtime"]
    rollback = Namespace(state=args.state, prior_sha256=args.prior_sha256, action="rollback")
    with pytest.raises(ValueError, match="unbound prior study"):
        generations.binding(rollback)
    with pytest.raises(ValueError, match="unbound prior study"):
        generations.binding(old)
    monkeypatch.setattr(packet_history, "_proposal", lambda *_: None)
    latest = generations.binding(current)
    assert "narrow_advice" in latest["runtime"] and "packet_advice" not in latest["runtime"]
    assert generations.binding(rollback) == latest
    memory = experience.Memory(args.state / "review/load-advice")
    memory.verify()
    assert [r["kind"] for r in memory.entries()] == [
        odd_feedback.KIND, "cuda.mixed.recovery.v1", "cuda.mixed.recovery.v2"]
