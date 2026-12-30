"""Refuse enrolment drift, leakage and false transfers on the real CPU captures."""

from copy import deepcopy
from itertools import pairwise, permutations

import pytest

from lab.portable_gpu import dream_barrier_study as study

audit = study.audit
review = study.review
model = review.model
setup = audit.setup


@pytest.fixture(scope="module")
def records():
    return tuple(map(study.read, ("serial", "http", "worker")))


def test_balance_and_negative_controls():
    orders = [o for _, _, o in setup.SCHEDULE]
    assert all(set(col) == set("ACFX") for col in zip(*orders, strict=True))
    assert sorted(p for o in orders for p in pairwise(o)) == sorted(
        permutations("ACFX", 2)
    )
    assert len({t.prompt for n in (0, 1) for t in setup.tasks(n)}) == 32
    result = study.replay()
    assert result["http"] == result["worker"] == 256
    assert not result["matched_http"] and not result["diagnostic_survived"]
    assert result["placebo_also"] and result["worker_no_loss"] == {"C": 1, "F": 0}
    assert not any(result[k] for k in audit.p.plan.DENY)
    pairs = [
        p
        for b in result["wave_end"]
        for k, p in b["contrasts"].items()
        if k.startswith("F")
    ]
    assert len(pairs) == 8 and sum(r["larger_residual"] for r in pairs) == 3
    assert all(r["checkpoint_ns"] + r["residual_ns"] == r["end_ns"] for r in pairs)


@pytest.mark.parametrize("damage", ["model", "runtime", "token", "reference"])
def test_serial_boundary(records, damage):
    serial = deepcopy(records[0])
    k = next(iter(serial["ids"]))
    if damage == "model":
        serial["cpu"]["model"] = "other"
    if damage == "runtime":
        serial["cpu"]["native"]["backend/CPU"] = "other"
    if damage == "token":
        serial["ids"][k][0] += 1
    if damage == "reference":
        serial["reference"][k][2].pop()
    with pytest.raises(ValueError):
        setup.verify(serial)


def test_frozen_prediction_and_held_miss(records):
    _, http, _ = records
    blocks = http["blocks"]
    fit = model.fit(blocks[:2])
    assert fit == http["fit"]
    for training in (blocks, blocks[2:], blocks[:2][::-1]):
        with pytest.raises(ValueError):
            model.fit(training)
    with pytest.raises(ValueError):
        model.review(blocks, {**fit, "weight": 0.0})
    arms = model.index(blocks[2], setup.SCHEDULE[2])
    a, x = [
        model.compare(model.shifts(arms["F"], arms[k]), fit["weight"], 26, True)
        for k in "AX"
    ]
    assert not a["win"] and x["win"]
    assert a["mae_ns"]["learned"] > a["mae_ns"]["zero"]
    assert (
        a["mae_ns"]["learned"] + x["mae_ns"]["learned"]
        < a["mae_ns"]["zero"] + x["mae_ns"]["zero"]
    )
    rows = model.shifts(arms["F"], arms["X"])
    assert not model.compare([{**r, "live": False} for r in rows], 1, 26, True)["win"]
    other = deepcopy(arms["F"])
    for c in other["clients"].values():
        c["done"] = max(j["first"] for j in other["jobs"].values())
    assert not any(r["live"] for r in model.shifts(other, arms["X"]))


@pytest.mark.parametrize(
    "damage",
    ["early", "order", "missing", "clock", "duplicate", "client", "role", "alternate"],
)
def test_http_identity_and_timing(records, damage):
    serial, http, _ = records
    spec = setup.SCHEDULE[2]
    arms = model.index(deepcopy(http["blocks"][2]), spec)
    w = arms["F"]
    k = w["arrival"][-1]
    if damage == "early":
        w["clients"][k]["sent"] = w["signal"] - 1
    if damage == "order":
        w["arrival"].reverse()
    if damage == "missing":
        w["clients"].pop(k)
    if damage == "clock":
        w["calls"][0][2] = w["elapsed"] + 1
    if damage == "duplicate":
        ident = w["clients"][w["arrival"][0]]["id"]
        w["clients"][k]["id"] = w["jobs"][k]["id"] = ident
    if damage == "client":
        w["clients"][k]["answer"] = "0" + w["clients"][k]["answer"]
    if damage == "role":
        w["full"] = False
    if damage == "alternate":
        w["jobs"][k]["tokens"][0] += 1
    with pytest.raises(ValueError):
        review.wave(w, (*spec[:2], "F"), serial, set())


@pytest.mark.parametrize(
    "damage",
    [
        "route",
        "poll",
        "arm",
        "takes",
        "digest",
        "tokens",
        "job",
        "time",
        "terminal",
        "ticks",
        "fragment",
        "text",
        "missing",
        "adopt",
    ],
)
def test_exact_replay_and_delivery(records, damage):
    serial, http, worker = records
    replay = deepcopy(worker)
    w = replay["waves"][2]
    assert w["arm"] == "F"
    k = w["arrival"][-1]
    j = w["jobs"][k]
    if damage == "route":
        w["route"][0][1] = "x" * 64
    if damage == "poll":
        w["polls"][0][-1] = w["elapsed"]
    if damage == "arm":
        w["arm"] = "C"
    if damage == "takes":
        w["takes"][k] += 1
    if damage == "digest":
        j["digest"] = "0" * 64
    if damage == "tokens":
        j["tokens"][-1] += 1
    if damage == "job":
        j["slot"] += 1
    if damage == "time":
        j["worker"][0][0] = j["first"] - 1
    if damage == "terminal":
        j["terminal"] = j["worker"][-1][0] - 1
    if damage == "ticks":
        j["ticks"].reverse()
    if damage == "fragment":
        s = w["text"][k]
        s[0], s[1] = "", s[0] + s[1]
    if damage == "text":
        w["text"][k][-1] = "."
    if damage == "missing":
        replay["waves"].pop()
    if damage == "adopt":
        replay["adopt"] = True
    with pytest.raises(ValueError):
        audit.assess(replay, http, serial)
