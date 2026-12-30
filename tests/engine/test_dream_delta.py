"""Stop re-use, leakage and partial numerical comparisons in the CPU study."""

from copy import deepcopy

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_delta as plan
from lab.portable_gpu import dream_delta_ablation as tiles
from lab.portable_gpu import dream_delta_shadow as shadow
from lab.portable_gpu import dream_delta_study as first
from lab.portable_gpu import dream_delta_worker as worker


def test_new_panels_disjoint_and_same_requests_reverse():
    seen = {t.prompt for t in plan.old.tasks()}
    for module in (plan, shadow):
        for i in range(3):
            block = set()
            for w in (26, 55):
                a, b = (module.panel(i, w, d) for d in (0, 1))
                assert a == b[:6] + b[7:5:-1]
                block.update(t.prompt for t in a)
            assert len(block - seen) == 10
            seen.update(block)


@pytest.mark.parametrize("module", [plan.build, shadow.tiles])
def test_unrecognized_native_source_never_compiled(module):
    with pytest.raises(ValueError):
        module.source(b"unknown implementation")


@pytest.mark.parametrize("module", [worker, shadow])
def test_interrupted_claim_is_spent(tmp_path, monkeypatch, module):
    folder = tmp_path / "probe"
    db = Memory(folder / "experience")
    root = db.append("diagnosis", {}, {})
    monkeypatch.setattr(
        plan if module is worker else module,
        "design",
        lambda _: ([root], {"trial": {}}),
    )

    def fail(*args):
        raise TimeoutError

    monkeypatch.setattr(module, "execute", fail)
    with pytest.raises(TimeoutError):
        module.collect(None, folder)
    with pytest.raises(ValueError, match="consumed"):
        module.collect(None, folder)
    assert db.verify()["entries"] == 2


def test_failed_forecast_retired_without_using_holdouts_for_fit():
    raw = first.read("probe")
    design = {
        "prior": plan.prior(),
        "fit": 0,
        "prior_gain": 0.5,
        "schedule": [[*cell, None] for cell in plan.old.schedule("profile")],
    }
    expected = raw["forecast"]
    assert plan.fit(raw["waves"][:8], design) == expected
    with pytest.raises(ValueError, match="panel size"):
        plan.fit(raw["waves"], design)
    with pytest.raises(ValueError, match="prior drift"):
        plan.fit(raw["waves"][:8], {**design, "prior_gain": 0})
    assessment = first.review_trace.diagnose(raw, design)
    assert (
        assessment["retire_gain"]
        and assessment["mae"]["adaptive"] > assessment["mae"]["unchanged"]
    )
    assert not any(assessment[k] for k in plan.DENY)
    with pytest.raises(ValueError, match="changed prediction"):
        first.review_trace.diagnose(
            {**raw, "forecast": {**expected, "gain": 1.0}}, design
        )


def test_forecast_logged_before_hidden_panel():
    raw = first.read("probe")
    notes = first.read("receipts")
    assert notes[9][0] == "forecast"
    notes[9][1] = notes[10][1]
    with pytest.raises(ValueError, match="reordered"):
        first.review_trace.checkpoints(raw, notes)


@pytest.mark.parametrize("field", [1, 2, 3, 4, 5, 6, 7, 8, 9, 15])
def test_shadow_coverage_requires_every_state_and_positive_measurements(field):
    raw = tiles.read("shadow")
    nodes = deepcopy(raw["waves"][0]["profile"][0])
    nodes[-1][1][field] = -1
    with pytest.raises(ValueError):
        shadow.costs(nodes, 26, 1, 0)


def test_differential_checks_cannot_be_credited_twice():
    raw = tiles.read("shadow")
    table, size = tiles.make_table(raw)
    assert size == sum(12 * 18 * 16 * 7 * 128 * (128 + w) * 4 for w in (26, 55)) * 2
    assert len(table) == 4
    raw["waves"][-1] = raw["waves"][0]
    with pytest.raises(ValueError, match="duplicate"):
        tiles.evaluate(raw)


def test_timing_must_fit_observed_native_call():
    raw = tiles.read("shadow")
    raw["waves"][0]["profile"][0][-1][1][10] = raw["waves"][0]["elapsed"] * 3
    with pytest.raises(ValueError, match="impossible"):
        tiles.make_table(raw)


def test_wrong_decision_cannot_advance(tmp_path):
    db = Memory(tmp_path / "experience")
    db.append("delta.decision", {}, {"next": "ablate_row_locality"})
    with pytest.raises(ValueError, match="unverified"):
        shadow.design(db)
    with pytest.raises(ValueError, match="unverified"):
        plan.design(db)
    assert db.verify()["entries"] == 1
