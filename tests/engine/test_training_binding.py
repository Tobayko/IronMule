"""Reproduce the training inputs on CPU. All timings and HTTP results are synthetic."""
import copy
import math

import pytest
from test_generation_bundle import _trial
from test_generation_history import _comparison
from test_paired_watch import _result, archive  # noqa: F401
from test_transfer_advice import STOCK, _base, _grid

from ironmule import dream, reduction_policy
from ironmule._experience_store import encode
from ironmule.experience import Memory
from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import generations, reduction_session, verify_generations

TRAINING = "local-reduction-v1"


def _calibrate(memory, base, n=1):
    timings = _grid()
    oracle = {k: v * len(reduction_policy.ARMS) for k, v in journal.ORACLE.items()}
    row = {"binary": STOCK, "timings": timings, "oracle": oracle, "at_ns": n}
    return memory.append(journal.CALIBRATION, base, row), timings


def test_training_rejects_mismatched_imported_or_reused_calibration_before_dream(tmp_path, archive, monkeypatch):  # noqa: F811
    memory, remote = Memory(tmp_path / "live"), Memory(tmp_path / "elsewhere")
    base = _base(archive)
    base["runtime"]["training"] = TRAINING
    key, timings = _calibrate(memory, base)
    imported, _ = _calibrate(remote, base)
    memory.import_file(remote.export(tmp_path / "advice.zip"))
    h = journal.load(memory, base)
    monkeypatch.setattr(reduction_policy, "next_trial", lambda *a: pytest.fail("unbound calibration reached Dream"))
    swapped = [dict(t, us=1 / t["us"]) for t in timings]
    alias = [dict(t, rows=float(t["rows"])) for t in timings]
    assert alias == timings and encode(alias) != encode(timings)
    for candidate, rows in ((key, swapped), (key, alias), (imported, timings), ("0"*64, timings)):
        with pytest.raises(ValueError, match="calibration"):
            journal.propose(memory, base, h, candidate, rows)
    h.grids[key] = timings
    with pytest.raises(ValueError, match="calibration"):
        journal.propose(memory, base, h, key, timings)
    assert not list(memory.entries(kind=journal.PROPOSAL))


def test_replay_recomputes_worst_order_effect_and_rejects_veto_rewards(tmp_path, archive):  # noqa: F811
    memory = Memory(tmp_path / "experiment")
    base = _base(archive)
    for previous, candidate in ((None, 80), ("b", 115)):
        h = journal.load(memory, base)
        grid, _ = _calibrate(memory, base, h.state.revision + 1)
        shape = [128, 16] if previous is None else [512, 64]
        model = {"shape": shape, "parent": h.state.active, "calibration": grid}
        proposal = memory.append(journal.PROPOSAL, base, model, dependencies=[grid])
        binary = {**STOCK, "libggml-cuda.so": ("b" if previous is None else "c") * 64}
        data, source, canary = _comparison(archive, base, h, shape, binary, 100, candidate, STOCK)
        period = data["rounds"][1]
        arm = next(a for a in period["arms"] if a["name"] == "B")
        arm["result"] = _result(period["seed"], candidate + 7)
        verdict = reduction_session.watch(data)
        assert verdict["status"] == ("passed" if previous is None else "veto")
        state = journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict,
                               canary if verdict["passed"] else None, .5)
        payload = journal.load(memory, base).decisions[state.event]
        values = [r["performance"]["aggregate"]["output_tps"] for r in verdict["rounds"]]
        effects = [math.log(row["stronger_control"] / row["candidate"]) for row in values]
        if verdict["passed"]:
            assert payload["log_ratio"] == max(effects) > min(effects)
        for bogus in (min(effects), False, 0.):
            with pytest.raises(ValueError, match="effect"):
                journal._verify(memory, state.event, dict(payload, log_ratio=bogus), base, h.champion, STOCK, h.watch)


def _experiment(root, template, memory, base, ordinal, candidate):
    """Produce a genuine model and journal from controlled CPU measurements."""
    h = journal.load(memory, base)
    key, timings = _calibrate(memory, base, h.watch[-1]["at_ns"] + 1 if h.watch else 1)
    proposal, model = journal.propose(memory, base, h, key, timings)
    shape = model["shape"]
    binary = {**STOCK, "libggml-cuda.so": str(ordinal) * 64}
    data, source, canary = _comparison(template, base, h, shape, binary, 100, candidate, STOCK)
    verdict = reduction_session.watch(data)
    assert verdict["status"] == ("passed" if candidate < 100 else "veto")
    journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict,
                   canary if verdict["passed"] else None, .5)
    status = generations._status(journal.load(memory, base))
    folder = root / str(ordinal)
    folder.mkdir()
    (root / "status.json").write_bytes(encode(status))
    grid = next(r["payload"] for r in memory.entries(kind=journal.CALIBRATION) if r["id"] == key)
    rows = [r for r in timings if [r["threads"], r["parts"]] == shape]
    values = {"before": generations._status(h), "after": status, "model": model, "scope": data["scope"],
              "archive": data, "verdict": verdict, "calibration": {"timings": timings, "oracle": grid["oracle"]},
              "verification": {"timings": rows, "oracle": journal.ORACLE}}
    if verdict["passed"]:
        values["canary"] = canary
    for i, period in enumerate(data["rounds"]):
        for arm in period["arms"]:
            values[f"{i}-{arm['name']}"] = arm
    for name, value in values.items():
        (folder / f"{name}.json").write_bytes(encode(value))
    (folder / "generated.cu").write_bytes(source)
    memory.export(folder / "experience.zip")
    return values


def _no_planner():
    pytest.fail("native Dream used during CPU verification")


@pytest.mark.skipif(dream._lib() is None, reason="Rust required only to produce the original proposals")
def test_training_reproduces_full_history_without_rust_and_refuses_a_second_grid(tmp_path, archive, monkeypatch):  # noqa: F811
    memory, base = Memory(tmp_path / "live"), _base(archive)
    base["runtime"]["training"] = TRAINING
    _experiment(tmp_path, archive, memory, base, 1, 84)
    _experiment(tmp_path, archive, memory, base, 2, 112)
    last = _experiment(tmp_path, archive, memory, base, 3, 81)
    assert last["model"]["training_rows"] == 270
    monkeypatch.setattr(dream, "_lib", _no_planner)
    h = journal.load(Memory(memory.root), base)
    result = verify_generations.verify(tmp_path)
    assert result["reported_winner"] == h.state.active and result["promotions"] == 2
    assert not result["import_authorized"]
    rows = {r["id"]: r for r in memory.entries(scope=base)}
    proposal = rows[h.decisions[h.state.event]["proposal"]]["payload"]
    for change in ("calibration", "weights", "prediction", "shape", "previous", "training_rows", "watcher",
                   "cost", "errors", "observations", "posterior", "oracle", "stale", "score"):
        damaged = copy.deepcopy(rows)
        model = damaged[h.decisions[h.state.event]["proposal"]]["payload"]
        if change == "calibration":
            damaged[proposal["calibration"]]["payload"]["timings"][0]["us"] *= .5
        elif change == "weights":
            model["weights"][-1] += .1
        elif change == "prediction":
            model["predictions"]["128x16"] -= .05
        elif change == "shape":
            model["shape"][0] = float(model["shape"][0])
        elif change == "previous":
            model["calibration"] = next(iter(h.grids))
        elif change == "training_rows":
            model["training_rows"] = 270.
        elif change == "watcher":
            model["watcher"]["minimum_gain"] = 0.
        elif change == "oracle":
            damaged[proposal["calibration"]]["payload"]["oracle"] = journal.ORACLE
        elif change == "stale":
            damaged[proposal["calibration"]]["payload"]["at_ns"] = h.watch[-2]["at_ns"]
        elif change == "score":
            model["score"] += .25
        else:
            passed, vetoed = (reduction_policy._arm(t["shape"]) for t in h.trials[:2])
            if change == "cost":
                model["replay"][passed]["cost_s"] += .25
            elif change == "errors":
                model["replay"][vetoed]["failures"] = 0
            elif change == "observations":
                model["replay"][passed]["observations"] = True
            else:
                model["replay"][passed]["posterior_mean"] *= -1
        with pytest.raises(ValueError):
            journal._replay_records(memory, base, h.state, damaged)
    path = tmp_path / "3" / "verification.json"
    changed = copy.deepcopy(last["verification"])
    changed["timings"][0]["parts"] = 128 if changed["timings"][0]["parts"] != 128 else 64
    path.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="specialized probe"):
        verify_generations.verify(tmp_path)


@pytest.mark.skipif(dream._lib() is None, reason="Rust required only to produce the original proposals")
def test_specialization_uses_absolute_predictions_and_the_verified_champion(tmp_path, archive, monkeypatch):  # noqa: F811
    memory, base = Memory(tmp_path / "live"), _base(archive)
    base["runtime"]["training"] = TRAINING
    _experiment(tmp_path, archive, memory, base, 1, 84)
    h = journal.load(memory, base)
    key, timings = _calibrate(memory, base, h.watch[-1]["at_ns"] + 1)
    grid = next(r for r in memory.entries(kind=journal.CALIBRATION) if r["id"] == key)
    grids = [*h.grids.values(), timings]
    model = reduction_policy.train(grids, h.trials)
    relative = reduction_policy.next_trial(grids, h.trials, h.champion["shape"])
    model.update(strategy={}, shape=h.champion["shape"], calibration=key, watcher=generations._status(h)["learning"])
    proposal = {"payload": model, "dependencies": [*h.grids, key]}
    monkeypatch.setattr(dream, "_lib", _no_planner)

    def replay():
        journal.check_training(base, proposal, grid, h.grids, h.trials, h.champion, h.watch)

    replay()
    model["shape"] = relative["shape"]
    with pytest.raises(ValueError, match="champion"):
        replay()
    model["shape"] = h.champion["shape"]
    model["predictions"] = relative["predictions"]
    with pytest.raises(ValueError, match="predictions"):
        replay()


def test_specialized_probe_rejects_duplicate_width_invalid_timing_and_boolean_alias():
    base = {"runtime": {"training": TRAINING}}
    shape = [128, 16]
    rows = [r for r in _grid() if [r["threads"], r["parts"]] == shape]
    journal.check_probe(base, {"timings": rows}, shape)
    for field, value in (("rows", 2), ("rows", True), ("threads", 128.), ("us", -1), ("us", True)):
        changed = [dict(rows[0], **{field: value}), *rows[1:]]
        with pytest.raises(ValueError, match="specialized probe"):
            journal.check_probe(base, {"timings": changed}, shape)


@pytest.mark.skipif(dream._lib() is None, reason="Rust required only to produce the original proposals")
def test_unseeded_choice_and_initial_advice_must_be_accounted_for(tmp_path, archive, monkeypatch):  # noqa: F811
    memory, base = Memory(tmp_path / "live"), _base(archive)
    base["runtime"]["training"] = TRAINING
    key, timings = _calibrate(memory, base)
    h = journal.load(memory, base)
    journal.propose(memory, base, h, key, timings)
    grid, = memory.entries(kind=journal.CALIBRATION)
    proposal, = memory.entries(kind=journal.PROPOSAL)
    model = proposal["payload"]
    monkeypatch.setattr(dream, "_lib", _no_planner)

    def replay():
        journal.check_training(base, proposal, grid, {}, [], None, [])

    replay()
    initial = model["shape"]
    model["shape"] = [512, 16]
    with pytest.raises(ValueError, match="misranked"):
        replay()
    model.update(unseeded_shape=initial, advice={"shape": [512, 16], "archive_sha256": "a"*64})
    replay()
    model["advice"]["shape"] = [512, 64]
    with pytest.raises(ValueError, match="advice"):
        replay()


def test_old_summary_is_still_readable_but_exact_calibration_types_matter(tmp_path, archive, monkeypatch):  # noqa: F811
    _trial(tmp_path, archive)
    monkeypatch.setattr(dream, "_lib", _no_planner)
    assert verify_generations.verify(tmp_path)["promotions"] == 1
    grid = {"timings": [], "oracle": dict(journal.ORACLE, matched=40.)}
    (tmp_path / "1" / "calibration.json").write_bytes(encode(grid))
    with pytest.raises(ValueError, match="incorrect verification"):
        verify_generations.verify(tmp_path)
