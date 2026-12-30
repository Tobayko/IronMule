"""Regression tests for the one-shot CPU segmentation credit assignment."""

import struct
import zlib
from fractions import Fraction

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_segment_review as review

predict = review.predict
audit = review.audit
panel = audit.panel


def test_hold_out_whole_prompts_and_shrink_to_pool_on_ties():
    train = [[False] * 1320 for _ in range(2)]
    fit = predict.fit(train)
    assert fit["rule"] == "pooled"
    assert fit["unit"] == "unique_prompt"
    assert fit["queries"]["dream"] == [6, 0]
    structured = [[b == 2 for b, _, _ in predict.POINTS] for _ in range(2)]
    prior = predict.fit(structured)
    assert prior["rule"] == "layer"
    assert prior["queries"]["dream"] == [3, 0]
    assert prior["switches"] == [0, 0, 880]
    assert Fraction(prior["folds"]["layer"][0]) < Fraction(prior["folds"]["pooled"][0])


def test_repeated_training_and_incomplete_masks_rejected():
    with pytest.raises(ValueError):
        predict.fit([[False] * 1320] * 3)
    with pytest.raises(ValueError):
        predict.fit([[False] * 1319] * 2)
    with pytest.raises(ValueError):
        predict.fit([[1] * 1320] * 2)
    with pytest.raises(ValueError):
        review.report({}, {})


def test_separate_jobs_cover_every_counterfactual_without_pseudoreplication():
    controls = list(panel.jobs(False))
    trials = list(panel.jobs(True))
    assert len(set(controls)) == len(controls) == 42
    assert len(set(trials)) == len(trials) == 300
    assert controls == [k for k in trials if k[2] == 7]
    assert [k[:-1] for k in trials[:100]] == [k[:-1] for k in reversed(trials[-100:])]
    assert panel.spans(0, 29) == ((0, 29), (29, 26))
    assert panel.spans(2, 26) == ((0, 26), (26, 29))
    with pytest.raises(ValueError):
        panel.spans(5, 26)


@pytest.mark.parametrize(
    "damage", ["truncated", "appended", "multiple", "size", "duplicate"]
)
def test_trace_cannot_hide_a_second_payload(damage, monkeypatch):
    x = encode({"pool": [], "rows": []})
    raw = zlib.compress(x)
    assert audit.unpack(raw) == {"rows": [], "pool": []}
    if damage == "size":
        monkeypatch.setattr(audit, "LIMIT", len(x) - 1)
    bad = {
        "truncated": raw[:-1],
        "appended": raw + b"x",
        "multiple": raw + raw,
        "duplicate": zlib.compress(b'{"pool":[],"pool":[],"rows":[]}'),
        "size": raw,
    }
    with pytest.raises(ValueError):
        audit.unpack(bad[damage])


def fixture():
    digest = sha(struct.pack("<8i", *range(8)))
    return {
        "ranks": [[0] * 8 for _ in range(8)],
        "stages": {k: [0] * 8 for k in review.trace.ORDER},
        "ids": bytes(range(8)).hex() * 8,
        "workers": ["ff" + "00" * 31] * 2,
        "conv": [0, 0],
        "state": [0, 0],
    }, [digest]


@pytest.mark.parametrize(
    "fault", ["rank", "worker", "stage", "boolean", "index", "extra", "binding"]
)
def test_linked_worker_rank_and_stage_evidence(fault):
    row, pool = fixture()
    assert audit.layer(row, 8, 7, 0, pool, set()) == bytes([1] * 64)
    if fault == "rank":
        row["ids"] = "01" + row["ids"][2:]
    if fault == "worker":
        row["workers"][1] = "00" * 32
    if fault == "stage":
        del row["stages"]["r_attn_output"]
    if fault == "boolean":
        row["conv"][1] = False
    if fault == "index":
        row["ranks"][0][1] = -1
    if fault == "extra":
        row["state"].append(0)
    if fault == "binding":
        row["ids"] = "0100" + row["ids"][4:]
    with pytest.raises(ValueError):
        audit.layer(row, 8, 7, 0, pool, set())


@pytest.mark.parametrize("bad", [[7, 0], [1, 1], [1], [2, 3, 4], [True, 0], [-1, 0]])
def test_budget_does_not_count_duplicates_or_stock(bad):
    with pytest.raises(ValueError):
        review.search(
            [], {"grid": [0, 1], "coordinate": [6, 4], "dream": bad}, "native"
        )


def test_same_is_not_a_rescue_when_intact_path_changed():
    queries = {"grid": [0, 1], "coordinate": [6, 4], "dream": [5, 0]}
    cases = [
        {"same": [0], "native": [], "harm": [0]},
        {"same": [7], "native": [7], "harm": []},
    ]
    same = review.search(cases, queries, "same")
    assert same["uniform"] == "2/7" and same["uniform_subsets"] == 21
    assert same["rescues"] == {"grid": 1, "coordinate": 0, "dream": 1}
    native = review.search(cases, queries, "native")
    assert (
        native["uniform"] == "0" and native["unsolved"] == native["stock_matches"] == 1
    )
    assert native["touched_intact"] == {"grid": 1, "coordinate": 0, "dream": 1}


def report():
    return {
        "cases": [
            {"i": i, "cut": cut, "local": True, "native": [], "same": [0]}
            for i in range(4)
            for cut in (26, 29)
        ],
        "scores": [
            {"task": task, "cut": cut, "eligible": True, "improved": True}
            for task in ("record", "copy")
            for cut in (26, 29)
        ],
        "edges": [
            {"contrasts": [{"coincide": True} for _ in range(12)]} for _ in range(12)
        ],
    }


@pytest.mark.parametrize("key", ["eligible", "improved"])
def test_one_failed_held_out_group_vetoes_transfer(key):
    r = report()
    assert review.decide(r)["forecast_supported"]
    r["scores"][-1][key] = False
    d = review.decide(r)
    assert d["retire_rule"] and not d["forecast_supported"]
    assert d["next"]["target"] == "avoid_split_preserve_complete_prompt"
    assert not any(
        d[k]
        for k in (
            "repeat",
            "launch_authorized",
            "adopt",
            "change_watcher",
            "service_change",
            "g2",
        )
    )
    r["cases"][-1]["local"] = False
    assert review.decide(r)["next"]["target"] == "trace_earliest_counterexample"
    r["edges"][-1]["contrasts"][-1]["coincide"] = False
    assert (
        review.decide(r)["next"]["target"] == "check_actual_down_inputs_and_reduction"
    )
    r["cases"].pop()
    with pytest.raises(ValueError):
        review.decide(r)
