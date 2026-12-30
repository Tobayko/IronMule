"""Real journal, planner and Watcher. All request timings here are synthetic."""

from copy import deepcopy

import pytest
from test_paired_watch import archive  # noqa: F401
from test_training_binding import _calibrate, _experiment
from test_transfer_advice import STOCK, _base

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_performance_generation as link
from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import generations, verify_generations


def local(template):
    base = _base(template)
    base["runtime"].update(training=journal.TRAINING, performance_model=link.VERSION)
    return base


def test_local_forecast_rebuild_veto_and_rollback(tmp_path, archive):  # noqa: F811
    memory = Memory(tmp_path / "live")
    base = local(archive)
    study = tmp_path / "series"
    study.mkdir()

    def trial(n, t):
        values = _experiment(study, archive, memory, base, n, t)
        fresh = journal.load(Memory(memory.root), base)
        assert fresh.state.revision == n
        outcome = fresh.decisions[fresh.state.event][link.OUTCOME]
        predictor = values["model"][link.FORECAST]
        assert outcome["prediction"] == sha(encode(predictor))
        assert not outcome["permission"] and len(outcome["diagnosis"]["residual"]) == 84
        assert (
            outcome["observation"]["answers"] == 636
            and outcome["observation"]["identity"]
        )
        assert all(
            link.FORECAST not in obj and link.OUTCOME not in obj
            for obj in (values["archive"], values["verdict"])
        )
        assert (
            generations._status(fresh)["performance"]["trial"]
            == outcome["observation"]["trial"]
        )
        assert outcome["work"]["model"] == base["gguf_sha256"]
        assert outcome["work"]["nominal_dram"] is None
        assert outcome["work"]["device"] == base["hardware"]["device_sha256"]
        assert outcome["work"]["measured_memory_bytes"] is None
        assert outcome["fifo"]["unobserved"] == 32
        assert generations._status(fresh)["performance"]["work_source"] == sha(
            encode(outcome["work"])
        )
        return fresh, predictor

    winner, first = trial(1, 85)
    assert first["estimate"]["trained"] == 0 and first["reference"]["priority"] is None
    blocked, second = trial(2, 106)
    assert (
        blocked.state.active == winner.state.active
        and second["estimate"]["trained"] == 0
    )
    assert second["reference"]["reference"] == "promoted"
    assert second["reference"]["balance"]["predicted_time_saving"] is None
    assert second["reference"]["work_source"] == sha(
        encode(winner.trials[-1][link.OUTCOME]["work"])
    )
    assert (
        second["reference"]["evidence"]
        == winner.trials[0][link.OUTCOME]["observation"]["trial"]
    )
    latest, third = trial(3, 80)
    assert latest.state.generation == 2 and third["estimate"]["trained"] == 1
    assert (
        third["reference"]["reference"] == "comparison"
        and third["reference"]["repeated_worst"]
    )
    assert (
        third["estimate"]["pass_observations"] == 0
        and third["estimate"]["pass_probability"] < 0.5
    )
    delta = latest.trials[-1][link.OUTCOME]["balance"]
    assert (
        third["reference"]["balance"]["predicted_time_saving"] == delta["forecast"] < 0
    )
    assert (
        delta["actual_time_saving"] > 0 and delta["error"] > delta["actual_time_saving"]
    )
    results = verify_generations.verify(study)
    assert (
        results["answers"] == 636 * 3
        and results["promotions"] == 2
        and results["import_authorized"] is False
    )
    journal.withdraw(memory, base, latest, "fixture rollback")
    restored = journal.load(Memory(memory.root), base)
    assert (
        restored.state.generation == 1 and restored.state.active == winner.state.active
    )
    grid, rows = _calibrate(memory, base, restored.watch[-1]["at_ns"] + 1)
    _, new = journal.propose(memory, base, restored, grid, rows)
    assert new[link.FORECAST]["training"]["excluded"]["withdrawn"] == 1
    assert new[link.FORECAST]["estimate"]["trained"] == 1
    foreign = deepcopy(base)
    foreign["hardware"]["device_sha256"] = "9" * 64
    cold = journal.load(memory, foreign)
    assert cold.state.active is None and not cold.trials
    copy = Memory(tmp_path / "remote")
    copy.import_file(memory.export(tmp_path / "proof.zip"))
    assert not journal.load(copy, base).trials


def test_corrupt_prediction_or_label_and_stale_runtime_fail_closed(tmp_path, archive):  # noqa: F811
    base = local(archive)
    memory = Memory(tmp_path / "state")
    tree = tmp_path / "test"
    tree.mkdir()
    values = _experiment(tree, archive, memory, base, 1, 80)
    (proposal,) = memory.entries(kind=journal.PROPOSAL)
    (calibration,) = memory.entries(kind=journal.CALIBRATION)
    for k in ("gain", "model", "protocol", "omitted"):
        model = deepcopy(proposal)
        detail = model["payload"][link.FORECAST]
        if k == "gain":
            detail["estimate"]["projected"][0] = 0.5
        elif k == "model":
            detail["estimate"]["state"] = "f" * 64
        elif k == "protocol":
            detail["version"] = "arbitrary"
        else:
            del model["payload"][link.FORECAST]
        with pytest.raises(ValueError, match="performance model"):
            journal.check_training(base, model, calibration, {}, [], None, [])
    h = journal.load(memory, base)
    p = deepcopy(h.trials[0])
    p[link.OUTCOME]["observation"]["gain"][-1] = 0.0
    with pytest.raises(ValueError, match="performance model"):
        journal._verify(memory, h.state.active, p, base, None, STOCK, [])
    for field in ("work", "fifo", "balance"):
        p = deepcopy(h.trials[0])
        del p[link.OUTCOME][field]
        with pytest.raises(ValueError, match="performance model"):
            journal._verify(memory, h.state.active, p, base, None, STOCK, [])
    assert encode(values["model"]) == encode(proposal["payload"])
    assert journal.load(memory, base).state == h.state
    for v in (None, True, "new"):
        wrong = deepcopy(base)
        wrong["runtime"][link.FIELD] = v
        with pytest.raises(ValueError):
            link.enabled(wrong)


def test_technical_failure_is_not_a_measured_veto(tmp_path, archive):  # noqa: F811
    memory = Memory(tmp_path / "state")
    base = local(archive)
    h = journal.load(memory, base)
    k, rows = _calibrate(memory, base)
    proposal, model = journal.propose(memory, base, h, k, rows)
    journal.failed(memory, base, h, proposal, model["shape"], 0.5, "TimeoutError", {})
    one = journal.load(memory, base)
    assert (
        one.state.active is None and one.trials[0][link.OUTCOME]["observation"] is None
    )
    k, rows = _calibrate(memory, base, one.watch[-1]["at_ns"] + 1)
    _, new = journal.propose(memory, base, one, k, rows)
    assert new[link.FORECAST]["estimate"]["trained"] == 0
    assert new[link.FORECAST]["training"]["excluded"] == {"error": 1}
