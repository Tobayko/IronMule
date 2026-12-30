"""Chronological integrity and shape independence in the offline panel comparison."""

from dataclasses import replace

import pytest

from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Proposal, Result
from lab.portable_gpu import dream_coverage598_search as race

labels = race.labels


def samples(source, start):
    d = source.model.domain
    m = len(source.model.p)
    a = len(source.model.center) - 3
    return tuple(
        Result(
            Proposal(
                sha(encode(i)),
                sha(encode(i % 4)),
                (1, i / 32, *(0 for _ in range(m - 2))),
            ),
            d,
            sha(encode([-i])),
            (0.5,) * a,
            0.25,
            True,
            10 + i,
        )
        for i in range(start, start + 4)
    )


def test_changed_hidden_answers_do_not_change_holdout_forecasts_or_first_payment():
    model = labels.model("build")
    model.study(sha(b"training"), (samples(model, 10),))
    start = samples(model, 1)
    first = labels.Panel("test", "build", 0, start)
    opposite = replace(
        first,
        results=tuple(
            replace(
                r,
                passed=False,
                utility=0,
                margins=(-0.5,) * len(r.margins),
                elapsed_ns=r.elapsed_ns * 100,
                image=sha(encode([True, i])),
            )
            for i, r in enumerate(start)
        ),
    )
    training = {
        "dream": model,
        "regression": model,
        "recent": model,
        "cold": labels.model("build"),
    }
    x, y = [race.replay(p, training) for p in (first, opposite)]
    assert x["training"] == y["training"] and x["responses"] != y["responses"]
    assert (
        x["predictions"] == y["predictions"]
        and x["forecast_errors"] != y["forecast_errors"]
    )
    for k in x["purchases"]:
        assert x["purchases"][k]["selected"][0] == y["purchases"][k]["selected"][0]
        if k in ("grid", "fixed", "ranking"):
            assert x["purchases"][k]["selected"] == y["purchases"][k]["selected"]
    for k in race.METHODS:
        assert x["curves"][k][0]["hit"] == 1 and y["curves"][k][-1]["hit"] == 0
    assert len(model.model.rows) == 4 and not training["cold"].model.rows
    with pytest.raises(ValueError):
        replace(first, results=(*start[:-1], start[0]))


def test_generated_axes_have_the_original_row_and_depth_meanings():
    axes = labels.COLUMNS
    for option in range(4):
        row = labels.features(
            556, 0, {"layouts": [{"single": str(option), "pair": "3"}]}
        )
        assert row[axes.index("single_row") + 1] == float(option & 1)
        assert row[axes.index("single_depth") + 1] == float((option >> 1) & 1)
    left = labels.features(582, 0, {"variants": [["1", 0]], "predicted_pass": False})
    right = labels.features(582, 0, {"variants": [["1", 0]], "predicted_pass": True})
    assert left == right
