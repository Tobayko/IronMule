"""Censor unavailable probes, reject overlap, replay the prior benchmark."""

from copy import deepcopy
from decimal import Decimal
from random import Random

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_performance_race as race


def hosts():
    rng = Random(17017)

    def actions():
        return [[rng.uniform(1.0, 3.0) + i for _ in range(8)] for i in range(6)]

    return [
        {
            "device": str(i) * 64,
            "study": str(i + 5) * 64,
            "blocks": [
                {"forward": actions(), "reverse": actions(), "cost": ["2.0"] * 6}
                for _ in range(3)
            ],
        }
        for i in range(4)
    ]


def test_censor_does_not_read_or_skip_timed_out_trial_or_use_hidden_values():
    models = race.train(hosts())

    class Restricted(list):
        def __getitem__(self, key):
            assert key == 0
            return super().__getitem__(key)

    for k in ("paid_clock", "fixed_openings"):
        if k == "paid_clock":
            data = Restricted([[1.0] * 8] + [None] * 5)
            f = race.plan(
                models, {"forward": data, "cost": ["1"] + ["3.000001"] * 5}, k
            )
            for path in f["paths"].values():
                for p in path:
                    assert (
                        p["order"] == [0]
                        and p["censored"] is not None
                        and p["pick"] == 0
                    )
                    assert Decimal(p["used_ms"]) == 4 and Decimal(p["finished_ms"]) == 1
            assert not f["paired_diagnostic"]
        else:
            b = hosts()[0]["blocks"][0]
            info = {"forward": b["forward"], "cost": b["cost"]}
            f = race.plan(models, info, k)
            for key, paths in f["paths"].items():
                assert len(paths) == (120 if key == "random" else 1)
                for p in paths:
                    assert len(set(p["order"])) == 4 and p["pick"] in p["order"]
                    assert Decimal(p["used_ms"]) == 8 and p["censored"] is None
                if key == "random":
                    continue
                pick = deepcopy(info)
                for i in set(range(6)) - set(paths[0]["order"]):
                    pick["forward"][i] = [6.0] * 8
                assert encode(race.plan(models, pick, k)["paths"][key]) == encode(paths)
            with pytest.raises(ValueError):
                race.plan(models, {**info, "reverse": None}, k)


def test_same_price_boundaries_prior_and_random_expectations_match_old_benchmark():
    model = race.train(hosts())
    block = hosts()[2]["blocks"][1]
    times = ["2", "1.99", "2.001", "2.001", "2.005", "2.02"]
    old = race.dream_clock._plans(
        model[4].prior_state, block["forward"], race.pc.costs(times)
    )
    frozen = race.plan(
        model, {"forward": block["forward"], "cost": times}, "paid_clock"
    )
    for new, k in (
        ("previous", "dream"),
        ("grid", "grid"),
        ("coordinate", "coordinate"),
        ("random", "random"),
    ):
        controls = old[1][k][0]
        for p, (order, ms, stop) in zip(frozen["paths"][new], controls, strict=True):
            assert tuple(p["order"]) == order and Decimal(p["finished_ms"]) == ms
            # The prior clock alone may attempt a fifth opening. The new
            # equal budget also has a hard four-opening cap for every method.
            assert (p["censored"] is not None) == (stop and len(order) < race.SLOTS)
            if stop and len(order) == race.SLOTS:
                assert Decimal(p["used_ms"]) == ms < Decimal(p["cap_ms"])
    anchor = [[3.0] * 8 for _ in range(6)]
    anchor[4] = [2.0] * 8
    grade = race.score(frozen, {"reverse": anchor, "validation_ms": times})
    assert grade["dominates_anchor"] == [4]
    assert grade["methods"]["wide"]["hit_count_sum"] == 2
    assert grade["methods"]["wide"]["hit_time_ms_sum"] == 4.005
    assert grade["methods"]["grid"]["hit"] == 0
    assert grade["methods"]["grid"]["hit_time_ms_sum"] == 0
    assert (
        grade["methods"]["random"]["hit"]
        == sum(4 in order for order, _, _ in controls) / 120
    )
    assert frozen["qualified_gains"] is None and not frozen["permission"]


def test_training_rejects_repeated_device_mirrors_and_stale_parameters():
    rows = hosts()
    for key in ("study", "device", "blocks"):
        bad = deepcopy(rows)
        bad[-1][key] = rows[0][key]
        with pytest.raises(ValueError):
            race.train(bad)
    model = race.train(rows)[4]
    model.prior_state["prior"][0][0][1] = 0.02
    with pytest.raises(ValueError):
        model.suggest({})
    with pytest.raises(ValueError):
        race.pc.costs(["1", "2", "3", "4", "5", "NaN"])
