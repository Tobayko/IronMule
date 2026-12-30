"""Regression tests on the sealed CPU profile, panel and two control orders."""

import json
from pathlib import Path

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_native_study as s

PIN = "0d82931fd8965d80546d008ba5012626eb6b5830db4c4f6036faaba76ad14144"
DATA = Path(s.__file__).parent / "results" / "epyc-native-20261226.json"


@pytest.fixture()
def data():
    return s.read(DATA, PIN)


def test_profile_supports_a_bounded_extension(data):
    first = s.adapt.panel.review(data["panel"])
    assert first["tile"] is None
    proposal = s.adapt.propose(data["panel"])
    assert proposal == data["forecast"]
    assert proposal["repeat_width"] == 12 and proposal["new_width"] == 24
    assert proposal["success_probability"] == {"24": [0.6, 0.7], "52": [0.1, 0.2]}
    res = s.adapt.evaluate(data["panel"], proposal, data["validation"])
    assert res["decision"] == {"24": 24, "52": 24} and not res["remaining_expansions"]
    assert res["repeat_brier"]["24"] == pytest.approx(0.2375)
    assert not any(res[k] for k in s.trace.DENY)
    assert data["pair-plan"]["calls"] == {"55": 368, "26": 368}


@pytest.mark.parametrize(
    "reason",
    [
        "duplicate",
        "missing",
        "clock",
        "oracle",
        "prediction",
        "panel",
        "validation",
        "backend",
        "build",
        "scope",
        "transfer",
    ],
)
def test_changed_observation_or_forecast_fails_closed(data, reason):
    trial = data["validation"]["rows"][0]
    if reason == "duplicate":
        trial["input"] = data["panel"]["rows"][0]["input"]
    if reason == "missing":
        data["panel"]["rows"].pop()
    if reason == "clock":
        trial["times"][1][1][0] = True
    if reason == "oracle":
        trial["output"] = "0" * 64
    if reason == "prediction":
        data["forecast"]["success_probability"]["24"][0] = 0.9
    if reason == "panel":
        data["panel"]["rows"][0]["times"][0][1][1] -= 1
    if reason == "validation":
        data["validation"]["rows"][-1]["times"] = [[10]]
    if reason == "backend":
        data["profile"]["native"]["backend/CPU"] = "1" * 64
    if reason == "build":
        data["kernel"]["binary"] = data["trace"]["binary"]
    if reason == "scope":
        data["profile"]["rows"][0]["elapsed_ns"] *= 3
    if reason == "transfer":
        data["pair-plan"]["calls"]["55"] -= 1
    with pytest.raises(ValueError):
        s.checks(data)


def test_unrecognized_ggml_translation_unit(data):
    with pytest.raises(ValueError):
        s.build.profile_source(b"")
    with pytest.raises(ValueError):
        s.tiles.generate(b"changed", data["profile"])
    with pytest.raises(ValueError):
        s.read(DATA, "f" * 64)


def test_spent_claim_survives_timeout(tmp_path):
    class Broken:
        def invoke(self, stage, inputs):
            assert stage == "profile" and not inputs
            assert len(list(db.entries(kind="native.claim"))) == 1
            raise TimeoutError

    db = Memory(tmp_path / "db")
    parent = db.append("bound", {}, {})
    with pytest.raises(TimeoutError):
        s.study(db, parent, None, runner=Broken())
    with pytest.raises(ValueError, match="incomplete"):
        s.study(db, parent, None, runner=Broken())


class RecordedDriver:
    """Exercise supervisor transitions without compilation or model invocation."""

    def __init__(self, data, memory):
        self.data = data
        self.memory = memory
        self.stages = []

    def invoke(self, stage, inputs):
        self.stages.append(stage)
        if stage in ("validation", "reference", "candidate"):
            anchor = "native.forecast" if stage == "validation" else "native.plan"
            (entry,) = self.memory.entries(kind=anchor)
            assert (
                entry["payload"]
                == inputs["forecast" if stage == "validation" else "pair-plan"]
            )
        names = {
            "profile": ["trace"],
            "trace": ["profile"],
            "screen": ["kernel", "panel"],
            "validation": ["extension", "validation"],
        }.get(stage, [stage])
        return {k: self.data[k] for k in names}


def test_replay_chain_and_interruptions(data, tmp_path, monkeypatch):
    # Real ID grading is checked separately using the pinned tokenizer.
    db = Memory(tmp_path / "db")
    parent = db.append("bound", {}, {})
    monkeypatch.setattr(s.grade, "grade", lambda *a: {"outcome": "reject"})
    monkeypatch.setattr(s.grade, "lessons", lambda *a: {"do_not_repeat": True})
    driver = RecordedDriver(data, db)
    first = s.study(db, parent, None, runner=driver)
    assert driver.stages == [
        "profile",
        "trace",
        "screen",
        "validation",
        "reference",
        "candidate",
    ]
    assert first["receipts"] == PIN
    assert first == s.study(db, parent, None, runner=driver)
    assert first == s.study(db, parent, None, receipts=data)
    assert len(driver.stages) == 6 and db.verify()["entries"] == 9
    with pytest.raises(ValueError, match="conflict"):
        s.study(db, "a" * 64, None)
    data["candidate"]["rows"][0]["runs"][0]["hits"][0] += 1
    with pytest.raises(ValueError, match="conflicting"):
        s.study(db, parent, None, receipts=data)


def test_counter_and_negative_control_mutations(data):
    run = data["candidate"]["rows"][0]["runs"][1]
    assert run["arm"] == "B"
    run["hits"][1] -= 1
    with pytest.raises(ValueError, match="invocations"):
        s.grade.run_stats(run, "B", 0, (), None, data["pair-plan"])
    run["hits"][1] += 1
    run["decode_hits"] = 1
    with pytest.raises(ValueError, match="decode"):
        s.grade.run_stats(run, "B", 0, (), None, data["pair-plan"])
    data["reference"]["negative_pick"] = -1

    class Tok:
        n_vocab = 1_000_000

    with pytest.raises(ValueError, match="negative sentinel"):
        s.grade.grade(
            data["pair-plan"],
            data["reference"],
            data["candidate"],
            data["extension"]["binary"],
            Tok(),
        )


def test_unchanged_wrong_answer_and_faster_pair_are_not_enough():
    def row(latency):
        return {
            "correct": [True, False],
            "reply": "same",
            "tokens": 5,
            "first_call_ns": [latency, latency],
            "clock": dict.fromkeys(s.grade.clocks.METRICS, latency),
        }

    arms = {"A": row(100), "B": row(90), "X": row(110)}
    assert s.grade.contrast(arms, row(100))["losses"] == ["accuracy"]
    arms["B"]["clock"]["first55"] = 101
    assert s.grade.contrast(arms, row(100))["losses"] == ["first55", "accuracy"]
    arms["B"]["reply"] = "different"
    assert "oracle" in s.grade.contrast(arms, row(100))["losses"]


def test_candidate_order_and_native_identity_are_pinned(data):
    for seed in s.pair.SEEDS:
        subset = [(i, o) for k, i, o in s.pair.blocks() if k == seed]
        assert set(subset) == {(i, o) for i in (0, 1) for o in ("ABX", "BAX")}
    assert [s.pair.blocks()[i][1] for i in range(0, 24, 4)] == [0, 1] * 3
    assert len({s.pair.tasks(v)[1].prompt for v in s.pair.SEEDS}) == 3
    with pytest.raises(ValueError):
        s.read(DATA, s.sha(json.dumps(data).encode()))


@pytest.mark.parametrize(
    "old,new,previous,current,label",
    [
        (1, 1, True, True, "unchanged_correct"),
        (1, 1, False, False, "unchanged_wrong"),
        (1, 2, True, False, "regression"),
        (1, 2, False, False, "different_wrong"),
        (1, 2, False, True, "fixed"),
        (1, 2, True, True, "correct_alternative"),
    ],
)
def test_failure_attribution(old, new, previous, current, label):
    from lab.portable_gpu.dream_native_audit import classify

    assert classify([old], [new], previous, current) == label
    with pytest.raises(ValueError):
        classify([1], [1], True, False)
