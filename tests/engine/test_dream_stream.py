"""Controls must survive replay, including negative timing and identity tests."""

from copy import deepcopy

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_stream as plan
from lab.portable_gpu import dream_stream_review as check
from lab.portable_gpu import dream_stream_study as study


def test_crossed_and_balanced():
    schedule = list(plan.panels())
    assert len({(s, k) for s, k, _ in schedule}) == len(schedule) == 8
    for copy in (True, False):
        orders = [o for s, k, o in schedule if k.startswith("copy") == copy]
        for position in range(4):
            assert sorted(o[position] for o in orders) == sorted("ACFX")
    for seed in plan.http.SEEDS:
        assert plan.tasks(seed, "short") == plan.tasks(seed, "long")[::-1]
        assert plan.tasks(seed, "copy1") != plan.tasks(seed, "copy14")
    with pytest.raises(ValueError):
        plan.tasks(90, "long")


def test_persistent_one_use_claim_and_parent(tmp_path):
    with plan.locked(tmp_path) as db:
        with pytest.raises(ValueError):
            plan.design(db)
        plan.claim(db, "stream_serial", {}, {"diagnostic": True}, [])
        with pytest.raises(BlockingIOError), plan.locked(tmp_path):
            pytest.fail("another writer entered")
    db = Memory(tmp_path / "experience")
    with pytest.raises(ValueError):
        plan.claim(db, "stream_serial", {}, {"diagnostic": False}, [])
    assert db.verify()["entries"] == 1


@pytest.fixture(scope="module")
def records():
    return study.read("http"), study.read("serial"), study.read("inputs")


def one(w, serial, inputs):
    tasks = plan.tasks(w["seed"], w["case"])
    ids = {t.key: inputs[plan.identity(t)] for t in tasks}
    return check.review(
        w, (w["seed"], w["case"], w["arm"]), tasks, ids, serial["rows"], set()
    )


@pytest.mark.parametrize(
    "damage",
    [
        "slot",
        "first",
        "answer",
        "worker",
        "native",
        "reordered",
        "member",
        "count",
        "take",
        "completion",
        "missing_clock",
        "early_read",
        "late_ready",
        "queue",
        "poll",
        "injected",
        "wrong_pair",
    ],
)
def test_damage_is_not_a_valid_trace(records, damage):
    data, serial, inputs = records
    w = deepcopy(next(v for v in data["waves"] if v["full"] and v["polls"]))
    one(w, serial, inputs)
    a, b = w["arrival"]
    job = w["jobs"][a]
    if damage == "slot":
        job["slot"] = w["jobs"][b]["slot"]
    elif damage == "first":
        w["clients"][a]["first"] = job["queued"]
    elif damage == "answer":
        w["clients"][a]["answer"] += "0"
    elif damage == "worker":
        job["worker"][0][-1] += 1
    elif damage == "native":
        w["route"][0][1] = "0" * 64
    elif damage == "reordered":
        w["arrival"].reverse()
    elif damage == "member":
        w["route"][0][2] *= 2
    elif damage == "count":
        w["counts"]["calls"] += 1
    elif damage == "take":
        w["takes"][a] = len(w["route"])
    elif damage == "completion":
        w["clients"][a]["done"] = job["queued"]
    elif damage == "missing_clock":
        del w["events"][a]["ready"]
    elif damage == "early_read":
        w["events"][a]["accepted"] = 1
    elif damage == "late_ready":
        w["events"][a]["ready"] = job["admit"] + 1
    elif damage == "queue":
        w["events"][a]["dequeued"] = job["queued"] - 1
    elif damage == "poll":
        w["polls"][0][3] = w["elapsed"] + 1
    elif damage == "injected":
        w["extra"] = "unknown"
    elif damage == "wrong_pair":
        w["calls"][0][2] = w["calls"][0][1]
    with pytest.raises(ValueError):
        one(w, serial, inputs)


def test_control_preserves_receipts_without_clocks(records):
    data, serial, inputs = records
    for w in data["waves"]:
        if w["full"]:
            continue
        assert w["events"] == {} and not w["calls"] and w["route"]
        assert all(clock[2:] == [None, None] for clock in w["polls"])
    bad = deepcopy(next(w for w in data["waves"] if w["arm"] == "C"))
    bad["route"][0][-1][0] += 1
    with pytest.raises(ValueError):
        one(bad, serial, inputs)


def test_no_selection_or_inference_from_partial_evidence(records):
    data, serial, inputs = records
    with pytest.raises(ValueError):
        study.assess({**data, "waves": data["waves"][:-1]}, serial, inputs)
    with pytest.raises(ValueError):
        study.assess({**data, "stopped": "quality"}, serial, inputs)
    with pytest.raises(ValueError):
        study.assess(data, serial, {})
    result = study.assess(*records)
    verdict = result["decision"]
    assert result["evidence"]["http_answers"] == 64
    assert not any(verdict[k] for k in plan.plan.DENY)
    assert not verdict["causal_proof"] and not verdict["new_gpu"]
    assert len(result["panels"]) == 8
    for row in result["panels"]:
        assert row["comparable"] == (len(set(row["route_signatures"].values())) == 1)
        for job in row["full"]["jobs"].values():
            assert (
                sum(job["to_first_ns"].values())
                == sum(job["before_ns"].values())
                == job["first_ns"]
            )
            assert sum(job["after_ns"].values()) + job["first_ns"] == job["done_ns"]
    altered = deepcopy(result["panels"])
    altered[0]["comparable"] = False
    assert not study.score.decision(altered)["eligible_for_overhead_summary"]
