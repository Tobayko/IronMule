"""Small adversarial controls for the post-hoc per-input transfer guard."""

import pytest

from lab.portable_gpu import dream_segment_branch as branch


def report():
    group = [b == 0 and t < 8 for b, t, _ in branch.predict.POINTS]
    train = branch.predict.fit([group, group])
    rows = [
        {"i": i, "cut": cut, "rank_changes": bytes(group).hex(), "matched_ids": [7]}
        for i in range(4)
        for cut in (26, 29)
    ]
    return {"forecast": train, "cases": rows}


def test_one_missing_ranking_cannot_benefit_from_the_family_mean():
    r = report()
    r["cases"][-1]["matched_ids"] = []
    scores = branch.risk(r)
    assert [s["better"] for s in scores] == [True] * 7 + [False]


def test_held_out_counterexample_stays_visible():
    r = report()
    r["cases"][4]["rank_changes"] = bytes(1320).hex()
    assert [s["case"] for s in branch.risk(r) if not s["better"]] == [[2, 26]]


@pytest.mark.parametrize(
    "kind", ["duplicate", "missing", "wrong_values", "changed_model"]
)
def test_failed_risk_control(kind):
    r = report()
    if kind == "missing":
        r["cases"].pop()
    if kind == "duplicate":
        r["cases"][2] = r["cases"][1]
    if kind == "changed_model":
        r["forecast"]["rule"] = "pooled"
    if kind == "wrong_values":
        r["cases"][0]["rank_changes"] = "02" * 1320
    with pytest.raises(ValueError):
        branch.risk(r)


def test_wrong_profile_cannot_change_priority(tmp_path):
    p = tmp_path / "profile.zip"
    p.write_bytes(b"stale evidence")
    with pytest.raises(ValueError):
        branch.archived(p)
