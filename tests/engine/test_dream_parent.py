"""G1 dispatch evidence is diagnostic only, never a new service decision."""

import sqlite3

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_parent as parent
from lab.portable_gpu import dream_parent_replay as replay


def test_separate_population_pair_sensitivity_and_short_prompt_tradeoff():
    rows = replay.load()
    summary = replay.replay()
    assert len(rows) == 21 and summary["devices"] == 18
    assert sum(x["watcher"] == "passed" for x in rows) == 18
    assert sum(x["answers"] for x in rows) == 636 * 21
    assert summary["opposed_55_26"] == 41
    assert summary["localized_devices"] == 2 and summary["localized_orders"] == [
        "A,B,AA"
    ]
    localized = [c for c in summary["cases"] if c["localized"]]
    assert len(localized) == 2
    assert sorted(c["ungrouped"] for c in localized) == [[1], [14]]
    for c in localized:
        assert c["forecast"]["matched_devices"] == 1
        assert all(
            w["remaining_losses"]
            == ([] if w["wave"] in c["ungrouped"] else list(parent.TAILS))
            for w in c["without_wave"]
        )
    assert sum(bool(c["losses"]) for c in summary["cases"]) == 2
    assert summary["brier"]["with_grouping"] == pytest.approx(0.003386451258063138)
    assert summary["brier"]["without_grouping"] == pytest.approx(0.04241683813443072)
    assert rows[-1]["reasons"] == [f"A,B,AA: 2 {k} regressed" for k in parent.TAILS]
    assert rows[-1]["watcher"] == "veto"
    assert summary["next_experiment"]["max_sweeps"] == 1
    assert summary["next_experiment"]["include_true_singleton"] is True
    for report in [*rows, summary, summary["next_experiment"]]:
        assert all(report[k] is False for k in parent.NO_AUTH)


def test_timing_never_enters_the_target_prediction_and_orders_are_not_pooled():
    rows = replay.load()
    target = rows[-1]
    pool = [r for r in rows if r["device"] != target["device"]]
    with pytest.raises(ValueError, match="leakage"):
        parent.predict(rows, target["device"], "A,B,AA", True)
    p = parent.predict(pool, target["device"], "A,B,AA", True)
    assert p["matched_devices"] == 1 and p["training_devices"] == 17
    no_support = parent.predict(pool, target["device"], "B,A,AA", True)
    assert (
        no_support["matched_devices"] == 0
        and no_support["with_grouping"] == no_support["without_grouping"]
    )
    r = target["rounds"][0]
    # Spoof an intervention only on this device. The tail label changes.
    for k in parent.TAILS:
        key = k.replace("_p95", "")
        r["pairs"]["B"][-1][key] = r["pairs"]["B"][0][key]
        r["performance"]["2"][k]["candidate"] = max(
            v for w in r["pairs"]["B"] for v in w[key]
        )
    result = parent.analyze(rows)
    assert result["cases"][-2]["forecast"] == p
    assert result["cases"][-2]["losses"] == []
    assert result["next_experiment"] is None


def test_missing_replication_or_counterexample_stops_the_plan():
    rows = replay.load()
    assert parent.analyze(rows[:-1])["next_experiment"] is None
    rows[0]["rounds"][0]["pairs"]["B"][0]["prefill_delta"] = [0, 0, 0]
    res = parent.analyze(rows)
    assert res["misses_without_localization"] == 1 and res["next_experiment"] is None


@pytest.mark.parametrize(
    "damage",
    ["duplicate", "other_model", "other_seed", "misaligned", "partial", "control_p95"],
)
def test_fail_closed_before_learning(damage):
    rows = replay.load()
    r = rows[-1]["rounds"][0]
    if damage == "duplicate":
        rows.append(rows[0])
    elif damage == "other_model":
        rows[-1]["cohort"]["gguf_sha256"] = "0" * 64
    elif damage == "other_seed":
        r["seed"] += 1
    elif damage == "misaligned":
        r["pairs"]["AA"].reverse()
    elif damage == "partial":
        r["pairs"]["B"][-1]["prefill_delta"] = [1, 1, 149]
    else:
        r["performance"]["2"]["ttft_p95_ms"]["AA"] += 1
    with pytest.raises(ValueError, match="invalid parent"):
        parent.analyze(rows)


def test_pinned_input_and_transfer_rejected_before_journaling(tmp_path):
    p = tmp_path / "data"
    p.write_bytes(replay.DATA.read_bytes() + b" ")
    with pytest.raises(ValueError, match="unrecognized"):
        replay.load(p)
    with pytest.raises(ValueError, match="SHA-256"):
        replay.replay(additional=[(p, replay.DIGEST)], journal=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_restart_completes_only_local_history_and_rejects_corruption(
    tmp_path, monkeypatch
):
    full = replay.load()
    root = tmp_path / "journal"
    monkeypatch.setattr(replay, "load", lambda: full[:-1])
    first = replay.replay(journal=root)
    assert first["studies"] == 20
    # Crash before the analysis references the new observation.
    memory = Memory(root)
    scope = next(memory.entries())["scope"]
    memory.append("parent.observation", scope, full[-1])
    assert replay.replay(journal=root) == first
    monkeypatch.setattr(replay, "load", lambda: list(reversed(full)))
    second = replay.replay(journal=root)
    assert second["studies"] == 21
    monkeypatch.setattr(replay, "load", lambda: full[:-1])
    assert replay.replay(journal=root) == second
    assert memory.verify()["entries"] == 23
    backup = memory.export(tmp_path / "export.zip")
    other = Memory(tmp_path / "foreign")
    other.import_file(backup)
    assert replay.replay(journal=other.root) == first
    with sqlite3.connect(root / "experience.sqlite3") as db:
        db.execute("UPDATE records SET body=? WHERE seq=1", (b"{}",))
    with pytest.raises(ValueError, match="damaged"):
        replay.replay(journal=root)


def test_gap_only_cutoff_has_a_real_counterexample_and_missing_is_not_zero():
    report = parent.check_gap_hypothesis(replay.load())
    assert sum(r["observed"] for r in report.values()) == 141
    first = report["A,B,AA"]
    assert first["contradiction"] is True
    assert (first["shortest_miss_us"], first["longest_grouped_us"]) == (3401, 3679)
    assert first["device_held_out"] == {
        "false_alarms": 1,
        "missed_splits": 1,
        "abstentions": 0,
    }
    reverse = report["B,A,AA"]
    assert reverse["shortest_miss_us"] is None
    assert reverse["device_held_out"]["abstentions"] == reverse["observed"] > 0
