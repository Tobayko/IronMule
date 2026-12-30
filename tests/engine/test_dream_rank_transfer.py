"""Confirm what information and budget the alternative ranking can use."""

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_rank_transfer_replay as study

rank = study.rank


def test_a_higher_cost_cell_cannot_contribute_to_ranking_before_it_is_opened():
    train, offers, _ = study.archive._split(study.archive.DATA.read_bytes())
    original = offers[study.archive.TEST[0]][0]
    controller = study.race.pc.fit(train)
    prior = study.legacy.fit(study.race.pc._rows(train))
    rankers = {n: rank.fit(train[:n]) for n in (1, 2, 4)}

    class Restricted(list):
        def __getitem__(self, k):
            assert k in {0, 3}
            return super().__getitem__(k)

    rows = Restricted(original["forward"])
    cost = ["2", "7", "7", "1", "7", "7"]
    observed = [[i, rows[i]] for i in [0, 3]]
    opened = dict(observed)
    choice = controller.suggest(opened)["choice"]
    # The next action times out and consumes all five remaining units.
    path = {
        "order": [0, 3],
        "pick": choice,
        "censored": 4,
        "used_ms": "8",
        "finished_ms": "3",
        "inputs": sha(encode(observed)),
    }

    def predict(offer):
        return study._match(controller, rankers, prior, offer, path)

    x = predict({"forward": rows, "cost": cost})
    assert x["experiments"] == 2 and x["used_ms"] == "8"
    for pick in x["forecasts"].values():
        assert (
            pick["order"] == [0, 3]
            and pick["choice"] in [0, 3]
            and pick["permission"] is False
        )
    with pytest.raises(ValueError):
        predict({"forward": rows, "cost": cost, "reverse": original["forward"]})
    path["finished_ms"] = "2"
    with pytest.raises(ValueError):
        predict({"forward": rows, "cost": cost})


def test_per_action_centering_and_state_binding_survive_restart_and_reject_spliced_data():
    train, offers, _ = study.archive._split(study.archive.DATA.read_bytes())
    cases = offers[study.archive.TEST[0]][1]
    model = rank.fit(train)
    assert model == rank.fit(deepcopy(train))
    frozen = model.nominate(
        {i: cases["forward"][i] for i in [0, 1, 3]}, use_forward=False
    )
    assert frozen["deltas"] == [model.differences[i] for i in [0, 1, 3]]
    assert model.nominate({0: cases["forward"][0]})["choice"] == 0
    with pytest.raises(ValueError):
        replace(model, slope=(1.0,) * 8).nominate({0: cases["forward"][0]})
    for key in ("study", "device"):
        changed = deepcopy(train)
        changed[-1][key] = changed[0][key]
        with pytest.raises(ValueError):
            rank.fit(changed)
    changed = deepcopy(train)
    changed[-1]["blocks"][0]["forward"] = train[0]["blocks"][1]["reverse"]
    with pytest.raises(ValueError):
        rank.fit(changed)


def test_prespecified_rankings_reproduce_without_reopening_targets_for_selection():
    plan = Path(study.__file__).parent / "results" / "rtx-a6000-dream-rank-20261230.md"
    assert (
        sha(plan.read_bytes())
        == "9d4151df7cd06fe2da2991397c4840104b9ec43efc87e51d97f19d0814882346"
    )
    train, offers, held = study.archive._split(study.archive.DATA.read_bytes())
    plans, crosses = study.archive._plan(train, offers)
    frozen = study._freeze(train, offers, plans)
    assert study._digest(frozen) == study.DESIGN
    forged = deepcopy(frozen)
    changed = forged["paid_clock"][study.archive.TEST[0]][0]
    changed["forecasts"]["direct_4"]["deltas"][1] += 1e-4
    assert study._digest(forged) != study.DESIGN
    scores, _ = study.archive._grade(plans, crosses, held)
    for mode in study.race.MODES:
        paid = mode == "paid_clock"
        report = study._evaluate(frozen[mode], held, scores[mode])
        assert report["eligible_for_independent_study"] is False
        methods = report["methods"]
        original = methods["original"]
        # Reconstruct the losses on the raw reverse clock without calling
        # the evaluator's scalarization or its device aggregation.
        for rule, data in methods.items():
            direct = []
            count = 0
            for host in study.archive.TEST:
                for block, truth in zip(frozen[mode][host], held[host], strict=True):
                    decision = block["forecasts"][rule]
                    assert sorted(decision["order"]) == sorted(
                        block["forecasts"]["original"]["order"]
                    )
                    rows = truth["reverse"]
                    best = list(map(min, zip(*rows, strict=True)))
                    regret = [
                        max(math.log(a / b) for a, b in zip(row, best, strict=True))
                        for row in rows
                    ]
                    direct.append(regret[decision["choice"]] - min(regret))
                    count += int(decision["choice"] == 0)
            assert len(direct) == 12 and fmean(direct) == pytest.approx(
                data["mean_loss"], abs=1e-14
            )
            assert count == data["reference_choices"]
            assert data["mean_ranking"] + data["mean_search"] == pytest.approx(
                data["mean_loss"], abs=1e-14
            )
            for tag in ("mean_search", "mean_ms", "mean_probes"):
                assert data[tag] == original[tag]
        learned = methods["direct_4"]
        assert learned["reference_choices"] == (12 if paid else 11)
        assert learned["different_from_training_means"] == (0 if paid else 1)
        assert learned["regressed"] == (0 if paid else 1)
        assert all(not x["clear"] for x in report["comparisons"].values())
        assert len(report["comparisons"]) == len(study.race.CONTROL) + 2
