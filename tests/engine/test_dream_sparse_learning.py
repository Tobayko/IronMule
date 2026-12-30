"""A shared length, a paid timeout or a favourable omission can fake transfer."""

from copy import deepcopy

import pytest

from ironmule.trial_policy import Trial
from lab.portable_gpu import dream_sparse_learning as learn


def panel():
    contexts = {}
    scores = {}
    for i, sizes in enumerate(learn.CASES):
        for j in range(4):
            w = sum(sizes) if j < 3 else len(sizes)
            contexts[i, j] = learn.Load(w, (1, 0, 0, 0, 0, 0, 0))
            for a in learn.ARMS:
                scores[i, j, a] = Trial(0.5, 0.1, True, 100 + a)
    return contexts, scores


def test_training_excludes_all_cells_with_shared_length_including_one_short_last_layer():
    x, y = panel()
    train_on = (26, 41, 149)
    model, blind, fixed = learn.fit_fold(x, y, train_on)
    assert fixed == 1
    assert len(model.state()["samples"]) == 16 * 8
    for i, j, arm in y:
        if i in (0, 2):
            y[i, j, arm] = Trial(0.2, -0.5, False, 1)
            assert learn.identity((i, j), arm) not in model.state()["samples"]
    new, unloaded, choice = learn.fit_fold(x, y, train_on)
    assert model.state() == new.state() and unloaded.state() == blind.state()
    assert fixed == choice
    with pytest.raises(ValueError):
        learn.train({k: v for k, v in x.items() if k[0] != 2}, y)


def test_paid_timeout_discloses_no_label_or_unpurchased_answers():
    x, y = panel()
    seed = learn.fit_fold(x, y, (26, 41, 149))
    cell = 0, 0
    before = seed[0].state()
    load = x[cell]
    for cap in (1, 3):
        for method in learn.METHODS:
            calls = []
            path = learn.run(
                method,
                cap,
                seed,
                cell,
                load,
                lambda a, r, calls=calls: calls.append((a, r)),
                learn.ARMS[:cap] if method == "random" else (),
            )
            assert calls == [(path["actions"][0]["arm"], cap * load.unit_ns)]
            assert path["first"] is None and path["spent"] == path["cap"]
            assert path["strict"] == path["best"] == 0
            assert set(path["actions"][0]) == {
                "arm",
                "remaining",
                "forecast",
                "timeout",
            }
            assert seed[0].state() == before
    with pytest.raises(ValueError):
        learn.run("random", 3, seed, cell, load, lambda a, r: None, (1, 2, 1))
    with pytest.raises(ValueError):
        learn.run(
            "exploit", 3, seed, cell, load, lambda a, r: Trial(0.3, 0.1, True, r + 1)
        )


def test_rejections_and_slow_first_hit_are_counted_and_no_method_rebuys_a_label():
    x, y = panel()
    seed = learn.fit_fold(x, y, (26, 41, 149))
    cell = (0, 0)
    for method in learn.METHODS:
        calls = []

        def pay(a, remaining, calls=calls):
            assert a not in calls
            calls.append(a)
            if len(calls) == 1:
                return Trial(0.8, -0.01, False, 9)
            return Trial(0.3, 0.01, True, 10)

        path = learn.run(method, 3, seed, cell, x[cell], pay, (1, 6, 8))
        assert path["best"] == 0.8
        if method == "fixed":
            assert path["strict"] == 0 and path["spent"] == 9
            assert path["first"] is None and calls == [1]
        else:
            assert path["strict"] == 0.3 and path["spent"] == 29
            assert path["first"] == [2, 19] and len(calls) == 3
        if method == "coordinate":
            assert calls == [1, 2, 4]
    tie = {"strict_regret": 0.1, "hit_rate": 1.0, "spent_ns": 30, "censored_ns": 10}
    scores = {k: tie.copy() for k in ("fixed", *learn.MODELS)}
    assert learn.select(scores) == "fixed"
    scores["information"]["censored_ns"] = 9
    assert learn.select(scores) == "information"


def test_recompute_savings_and_keep_both_directions_of_a_label():
    entries = []
    for (i, j), load in panel()[0].items():
        for arm in learn.ARMS:
            entries.append(
                {
                    "case": i,
                    "layer": j,
                    "program": arm,
                    "width": load.width,
                    "work": {"histogram": list(load.histogram)},
                    "directions": [
                        {"elapsed": [12, 4, 8], "saved": 0.5, "won": True},
                        {"elapsed": [8, 10, 9], "saved": -0.25, "won": False},
                    ],
                }
            )
    _, scores = learn.responses(entries)
    assert scores[0, 0, 1] == Trial(0.125, -0.25, False, 51)
    for corrupt in (
        lambda rows: rows.pop(),
        lambda rows: rows.append(rows[1]),
        lambda rows: rows[1]["directions"].pop(),
        lambda rows: rows[2]["directions"][0].update(saved=0.9),
        lambda rows: rows[3]["directions"][1].update(won=True),
        lambda rows: rows[4]["directions"][0].update(elapsed=[0, 3, 5]),
        lambda rows: rows[5]["work"].update(histogram=[1] * 6 + [2]),
    ):
        changed = deepcopy(entries)
        corrupt(changed)
        with pytest.raises(ValueError):
            learn.responses(changed)
