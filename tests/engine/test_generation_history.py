"""Integration coverage for locally replayed generation comparisons and rollback."""
import copy
import json
import subprocess
import sys

import pytest
from test_paired_watch import (  # noqa: F401 - reuse archive fixture
    _generation,
    _result,
    archive,
)

from ironmule import reduce_codegen, reduction_policy
from ironmule._experience_store import sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    generation_history,
    paired_watch,
    reduction_session,
)


def _comparison(template, base, history, shape, binary, control_ms, candidate_ms, origin):
    data = _generation(copy.deepcopy(template), champion=history.champion is not None)
    source = reduce_codegen.generate([shape], default=shape)
    scope = dict(base, shape=shape, generated_sha256=sha(source), binary=binary)
    data.update(scope=scope, champion=history.champion, watch_history=history.watch)
    if history.champion is None:
        data["origin_binary"] = origin
    for period in data["rounds"]:
        for arm in period["arms"]:
            candidate = arm["name"] == "B"
            arm["result"] = _result(period["seed"], candidate_ms if candidate else control_ms)
            control_images = history.champion["binary"] if history.champion else origin
            images = binary if candidate else control_images
            for phase in ("before", "after"):
                arm[phase]["native"] = {key: images[name] for key, name in paired_watch.NATIVE.items()}
    snapshot = next(arm["after"] for arm in data["rounds"][0]["arms"] if arm["name"] == "B")
    canary = dict(snapshot, requests={"completed": 2, "failed": 0, "cancelled": 0},
                  prefill={"enabled": True, "mode": "all", "calls": 1, "prompts": 2, "rows": 200})
    return data, source, canary


def test_generation_progress_veto_withdraw_restart_and_restore(archive, tmp_path):  # noqa: F811
    memory = Memory(tmp_path / "live")
    base = {key: copy.deepcopy(value) for key, value in archive["scope"].items()
            if key not in {"generated_sha256", "binary", "shape"}}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a" * 64)
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    calibration = memory.append(generation_history.CALIBRATION, base, {"timings": timings, "binary": origin})
    initial = generation_history.load(memory, base)

    def trial(history, shape, digit, control_ms, candidate_ms):
        binary = {**origin, "libggml-cuda.so": digit * 64}
        data, source, canary = _comparison(archive, base, history, shape, binary, control_ms, candidate_ms, origin)
        proposal = memory.append(
            generation_history.PROPOSAL, base,
            {"shape": shape, "parent": history.state.active, "calibration": calibration},
            dependencies=[calibration])
        verdict = reduction_session.watch(data)

        def commit():
            return generation_history.decide(memory, base, history, proposal, data, source,
                                             generation_history.ORACLE, verdict, canary, .5)

        return data, verdict, commit

    _, verdict, first = trial(initial, [128, 16], "b", 100, 85)
    assert verdict["passed"]
    stock_tps = verdict["rounds"][0]["performance"]["aggregate"]["output_tps"]["stronger_control"]
    first_state = first()
    first_history = generation_history.load(Memory(memory.root), base)
    assert first_history.state == first_state
    assert first_history.origin == origin
    assert first_history.champion["shape"] == [128, 16]

    data, verdict, second = trial(first_history, [256, 32], "c", 85, 72)
    assert data["champion"] == first_history.champion and "origin_binary" not in data
    assert verdict["passed"]
    assert verdict["learning"]["counts"]["passed"] == 1
    frozen_history = data["watch_history"]
    data["watch_history"] = []
    with pytest.raises(ValueError, match="unverified generation decision"):
        second()
    data["watch_history"] = frozen_history
    second_state = second()
    second_history = generation_history.load(Memory(memory.root), base)
    assert second_history.state == second_state
    assert second_state.generation == 2

    with pytest.raises(ValueError, match="stale champion"):
        second()
    assert generation_history.load(Memory(memory.root), base).state == second_state

    _, verdict, slower = trial(second_history, [512, 16], "d", 72, 79)
    result = verdict["rounds"][0]["performance"]["aggregate"]["output_tps"]
    assert stock_tps < result["candidate"] < result["stronger_control"]
    assert verdict["status"] == "veto"
    assert verdict["observation"]["performance_regression"]
    assert verdict["learning"]["counts"]["passed"] == 2
    veto_state = slower()
    veto = generation_history.load(Memory(memory.root), base)
    assert veto.state == veto_state and veto.state.active == second_state.active
    assert [row["status"] for row in veto.watch] == ["passed", "passed", "veto"]

    before_withdrawal = memory.backup(tmp_path / "before-withdrawal.zip")
    rollback = generation_history.withdraw(memory, base, veto, "canary")
    restarted = generation_history.load(Memory(memory.root), base)
    assert restarted.state == rollback
    assert restarted.state.active == first_state.active and restarted.state.generation == 1
    assert restarted.champion == first_history.champion
    assert [row["status"] for row in restarted.watch] == ["passed", "passed", "veto", "revoked"]
    assert [trial["status"] for trial in restarted.trials] == ["passed", "withdrawn", "veto"]
    restart = (
        "import json, sys; from ironmule.experience import Memory; "
        "from lab.portable_gpu.generation_history import load; "
        "print(load(Memory(sys.argv[1]), json.load(sys.stdin)).state.active)"
    )
    child = subprocess.run(
        [sys.executable, "-c", restart, str(memory.root)],
        input=json.dumps(base), text=True, capture_output=True, check=True, timeout=30)
    assert child.stdout.strip() == first_state.active

    after_withdrawal = memory.backup(tmp_path / "after-withdrawal.zip")
    memory.restore(before_withdrawal)
    with pytest.raises(ValueError, match="missing|withdrawn"):
        generation_history.load(Memory(memory.root), base)
    memory.restore(after_withdrawal)
    assert generation_history.load(Memory(memory.root), base).state == rollback

    other_base = dict(base, hardware={"gpu": "elsewhere"})
    assert generation_history.load(Memory(memory.root), other_base).state == champion_store.State()
    foreign = Memory(tmp_path / "foreign")
    assert foreign.import_file(memory.export(tmp_path / "portable.zip")) > 0
    imported = generation_history.load(foreign, base)
    assert imported.state == champion_store.State()
    assert imported.champion is None and imported.watch == [] and imported.trials == []
    # A new target can try the retained first winner after rollback. It must
    # never seed the revoked second winner or import the old qualification.
    advice = generation_history._prior_winner(foreign, other_base)
    assert advice["shape"] == first_history.champion["shape"]
    assert advice["decision"] == first_state.active and advice["imported"]
    assert generation_history._prior_winner(foreign, dict(other_base, workloads=["changed"])) is None
    assert generation_history.load(foreign, other_base).state == champion_store.State()
