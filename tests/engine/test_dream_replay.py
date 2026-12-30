"""Recompute both published comparisons from measurements, including all losses."""

import json

import pytest

from lab.portable_gpu import dream_replay


def test_compact_replay_matches_both_budgets_and_http_diagnostic():
    expected = json.loads(
        dream_replay.DATA.with_name(
            "rtx-a6000-dream-learning-20261226.json"
        ).read_bytes()
    )
    replay = dream_replay.replay()
    assert replay["data_sha256"] == expected["data_sha256"]
    assert replay["http"]["summary"] == expected["http"]["summary"]
    assert replay["http"]["matched_contrasts"] == 9
    for study, comparison in [
        (replay["curve"][-1], "equal_count"),
        (replay["clock"], "elapsed"),
    ]:
        table = expected[comparison]
        assert study["blockers"] == table["blockers"]
        assert "grid" in study["blockers"] and "no_meta" in study["blockers"]
        assert not study["serving_authorized"] and not study["g2"]
        for current, record in zip(
            [study["overall"], *study["hosts"]],
            [table["overall"], *table["hosts"]],
            strict=True,
        ):
            for name in current:
                assert current[name] == pytest.approx(
                    record[name], rel=1e-10, abs=1e-12
                )
    for i, point in enumerate(replay["curve"]):
        assert {"training_hosts": i, **point["overall"]["dream"]} == pytest.approx(
            expected["curve"][i]
        )
    assert len(replay["diagnosis"]) == 9
    assert (
        sum(sum(row["interaction"]["consistent_sign"]) for row in replay["diagnosis"])
        == 21
    )
    for block, result in zip(
        expected["transfer"]["blocks"], replay["diagnosis"], strict=True
    ):
        assert block["order"] == result["order"] and block["choice"] == result["choice"]
        assert (block["proposed_plan"] == block["measured_plan"]) is block[
            "exact_plan_match"
        ]
        if not block["exact_plan_match"]:
            assert block["recorded_verdict_for_selected_plan"] is None
            assert block["measured_orders_if_matched"] is None
    assert (
        expected["transfer"]["matched"]
        == sum(v["exact_plan_match"] for v in expected["transfer"]["blocks"])
        == 1
    )


def test_changed_public_cost_cannot_silently_change_a_claim(tmp_path):
    changed = tmp_path / "costs.json"
    changed.write_bytes(dream_replay.DATA.read_bytes().strip())
    with pytest.raises(ValueError, match="digest"):
        dream_replay.replay(changed)
