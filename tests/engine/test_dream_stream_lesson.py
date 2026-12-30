"""Constrain what can be inferred from the same two repeatedly used seeds."""

import pytest

from lab.portable_gpu import dream_stream_lesson as lesson


def test_separate_native_and_admission_differences():
    packet = lesson.study.read("http")
    report = lesson.study.replay()
    r = lesson.analyze(report, packet)
    assert r["before_first_native"] and r["joint_copies"] == 16
    assert r["native_differences"] == 2
    assert report["decision"]["four_way_identical"] == 3
    assert (
        len(r["admission_cells"]) == 14
        and sum(len(x["arms"]) for x in r["admission_cells"]) == 32
    )
    assert r["short_arrived_first"] == 10 and r["long_processed_first"] == 16
    assert r["proposal"]["limit"] == 1 and not r["proposal"]["allow_live_scheduling"]
    assert r["post_hoc"] and not r["overlap_proves_cause"]
    assert all(not r[k] for k in lesson.p.plan.DENY)


def test_held_answers_cannot_choose_method():
    samples = lesson.endpoints(lesson.study.read("http")["waves"])
    seed = lesson.p.http.SEEDS[0]
    for field in ("first", "done"):
        rows = [r.copy() for r in samples]
        before = lesson.holdout(rows, seed, field)
        for r in rows:
            if r["seed"] == seed:
                r["actual"] = 26 if r["actual"] == 55 else 55
        after = lesson.holdout(rows, seed, field)
        assert before["chosen"] == after["chosen"]
        assert before["mistakes"][before["chosen"]] == 0
        assert after["mistakes"][after["chosen"]] == 8
    with pytest.raises(ValueError):
        lesson.holdout(samples[1:], seed, "first")


def test_only_observed_arrivals_enter_next_experiment():
    waves = lesson.study.read("http")["waves"]
    fixed = lesson.split(waves)
    for w in waves:
        for field in ("clients", "route", "calls", "events", "counts", "elapsed"):
            del w[field]
        for j in w["jobs"].values():
            b = j["batch"]
            j.clear()
            j.update(batch=b)
    assert lesson.split(waves) == fixed


def test_reject_relabelled_comparison():
    packet = lesson.study.read("http")
    report = lesson.study.replay()
    report["panels"][0]["comparable"] = not report["panels"][0]["comparable"]
    with pytest.raises(ValueError, match="changed analysis"):
        lesson.analyze(report, packet)


def test_no_standalone_promotion(tmp_path):
    with pytest.raises(ValueError, match="missing verified"):
        lesson.remember(tmp_path)
