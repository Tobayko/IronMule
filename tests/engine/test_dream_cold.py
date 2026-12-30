"""Disallow false execution, state drift, stale selection and cross-arm leakage."""

from collections import Counter

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_cold as plan
from lab.portable_gpu import dream_cold_build as build
from lab.portable_gpu import dream_cold_proof as proof
from lab.portable_gpu import dream_cold_review as check
from lab.portable_gpu import dream_cold_study as study
from lab.portable_gpu import dream_cold_worker as worker


def test_separated_states_and_balanced_stock_order():
    old = {t.prompt for t in build.previous.shadow.tasks()}
    fresh = plan.tasks()
    assert len({t.prompt for t in fresh} - old) == 30
    enrollment = {i: set() for i in range(3)}
    sequence = list(plan.schedule())
    assert len(sequence) == 20
    roles = Counter()
    for cell, order in sequence:
        i, w, a, d = cell
        jobs = plan.panel(*cell)
        enrollment[i].update(t.key for t in jobs)
        assert jobs[:6] + jobs[7:5:-1] == plan.panel(i, w, a, 1 - d)
        assert order[1] == "C"
        if i != 2:
            roles[w, a, order] += 1
    assert (
        len(set.union(*enrollment.values())) == sum(map(len, enrollment.values())) == 30
    )
    assert len(roles) == 8 and set(roles.values()) == {2}


def test_wrong_prior_not_selected(tmp_path):
    db = Memory(tmp_path / "experience")
    db.append(
        "delta.ablation",
        {},
        {"survivors": ["32"], "next": "require_new_cold_validation"},
    )
    with pytest.raises(ValueError, match="local ablation"):
        build.select(db)


@pytest.mark.parametrize("tile", [32, 0, "32", True])
def test_unrecognized_source_never_dispatched(tile):
    with pytest.raises(ValueError, match="changed source"):
        build.source(b"unknown", tile)


def test_failed_attempt_cannot_be_repaid(tmp_path, monkeypatch):
    folder = tmp_path / "study"
    db = Memory(folder / "experience")
    key = db.append("case", {}, {})
    monkeypatch.setattr(plan, "design", lambda _: ([key], {"trial": {}}))

    def fail(*args):
        raise TimeoutError

    monkeypatch.setattr(worker, "execute", fail)
    with pytest.raises(TimeoutError):
        worker.collect(None, folder, None)
    with pytest.raises(ValueError, match="consumed"):
        worker.collect(None, folder, None)
    assert db.verify()["entries"] == 2


def test_observed_dispatch_includes_all_decode_fallbacks():
    rows = study.read("run")["waves"]
    for row in rows:
        if row["arm"] != "C":
            assert not row["evidence"]
            continue
        (_, width, layout, _), _ = list(plan.schedule())[row["step"]]
        counts = proof.verify(row["evidence"], plan.shapes(width, layout))
        assert counts == {"direct": 720 if layout == "S" else 576, "stock": 720}


@pytest.mark.parametrize(
    "damage", ["missing", "double", "fallback", "width", "decode", "threads", "chunks"]
)
def test_dispatch_mask_corruption_rejected(damage):
    layers = study.read("run")["waves"][1]["evidence"]
    a, b = layers[0]
    if damage == "missing":
        layers.pop()
    elif damage == "double":
        b[2] |= a[2]
        b[4] = b[2].bit_count()
    elif damage == "fallback":
        a[2], a[3] = 0, a[2]
    elif damage == "width":
        a[0] = 55
    elif damage == "decode":
        end = layers[-1][1]
        end[2], end[3] = end[3], 0
    elif damage == "threads":
        layers[0].reverse()
    else:
        a[4] += 1
    with pytest.raises(ValueError):
        proof.verify(layers, plan.shapes(26, "S"))


@pytest.mark.parametrize(
    "mode", ["changed", "duplicate", "truncated", "swapped", "timed"]
)
def test_no_state_shortcuts(mode):
    rows = study.read("run")["waves"]
    s = rows[1]["states"]
    start = 0
    if mode == "changed":
        s[2][2] = "0" * 64
    elif mode == "duplicate":
        s[1][2] = s[0][2]
    elif mode == "truncated":
        s[0][1] -= 1
    elif mode == "swapped":
        s.reverse()
    else:
        start = 12
        rows[start]["states"] = s
    step = start // 3
    cell, order = list(plan.schedule())[step]
    with pytest.raises(ValueError, match="state"):
        check.packets(rows[start : start + 3], step, order, cell, 60_000_000_000)


def test_controller_cannot_replace_second_control_with_candidate():
    rows = study.read("run")["waves"][:3]
    rows[2] = rows[1]
    with pytest.raises(ValueError, match="worker"):
        check.packets(rows, 0, "ACX", [2, 26, "S", 0], 60_000_000_000)


def test_late_edit_detected_before_scoring():
    raw = study.read("run")
    events = study.read("receipts")
    check.checkpoints(raw, events)
    raw["waves"][-1]["wave"]["elapsed"] -= 1
    with pytest.raises(ValueError, match="checkpoint"):
        check.checkpoints(raw, events)


def test_projection_cannot_be_fit_after_collection():
    fixed = {"forecast": plan.forecast(32), "build": {"tile": 32}}
    fixed["forecast"]["elapsed_ratio"]["26J"] = 0.7
    with pytest.raises(ValueError, match="forecast drift"):
        check.diagnose({}, fixed)
