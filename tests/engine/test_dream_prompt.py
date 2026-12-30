"""Meaningful vetoes for cold-prompt targeting, controls, claims and transfer."""

from copy import deepcopy

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_prompt as plan
from lab.portable_gpu import dream_prompt_feedback as feedback
from lab.portable_gpu import dream_prompt_forecast as model
from lab.portable_gpu import dream_prompt_review as review
from lab.portable_gpu import dream_prompt_study as study
from lab.portable_gpu import dream_prompt_worker as worker

FOCUS = ["MUL_MAT", "q4_K", 1024, 3584]
DESIGN = {
    "training_panel": 0,
    "shrinkage": 0.5,
    "prior_log_effect": 0,
    "focus": FOCUS,
    "deadline_ns": 60_000_000_000,
}


def test_identity_and_slots_fixed_across_counterfactuals():
    prompts = set()
    for i in range(3):
        seen = set()
        for w in plan.WIDTHS:
            a, b = (plan.panel(i, w, d) for d in (0, 1))
            assert a == b[:6] + b[7:5:-1]
            assert {t.prompt for t in a}.isdisjoint(prompts)
            seen.update(t.prompt for t in a)
        assert len(seen) == 10
        prompts.update(seen)
    assert len(prompts) == 30
    assert [r[:3] for r in plan.schedule("stock")] == [
        r[:3] for r in plan.schedule("profile")
    ]


def test_no_profile_before_stock_and_no_retry_on_crash(tmp_path, monkeypatch):
    folder = tmp_path / "store"
    db = Memory(folder / "experience")
    root = db.append("ready.test", {}, {})
    monkeypatch.setattr(plan, "design", lambda _: ([root], {"trial": {}}))

    def stop(*args):
        raise TimeoutError

    monkeypatch.setattr(worker, "execute", stop)
    with pytest.raises(ValueError, match="stock run"):
        worker.collect(None, folder, "profile")
    with pytest.raises(TimeoutError):
        worker.collect(None, folder, "stock")
    with pytest.raises(ValueError, match="consumed"):
        worker.collect(None, folder, "stock")
    with pytest.raises(ValueError, match="stock run"):
        worker.collect(None, folder, "profile")
    assert Memory(folder / "experience").verify()["entries"] == 2


def test_wrong_serial_reference_preserved_and_stops_before_timing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(worker.trial, "reference", lambda *_: [["text"]])
    result = worker.waves(None, None, "stock", {}, tmp_path)
    assert result == {
        "reference": [["text"]],
        "waves": [],
        "forecast": None,
        "stopped": "reference",
    }
    assert (tmp_path / "reference.json").read_bytes() == b'[["text"]]\n'


def test_slow_first_cannot_be_cancelled_by_faster_pair_or_large_kernel_share():
    slow = {"leader": 31, "follower": 32, "elapsed": 70}
    separate = {"leader": 22, "follower": 46, "elapsed": 80}
    serial = [{"wall": 30}, {"wall": 30}]
    joint = {"wall": 50, "focus": 19, "matmul": 35, "unique_leader": True}
    c = feedback.contrast({"J": slow, "A": separate, "X": separate}, serial, joint)
    assert c["forecast"] == dict.fromkeys(c["forecast"], True)
    assert c["profile_combined_delta"] == -10
    assert c["after_focus_removal_gap"] == 1
    assert c["required_matmul_fraction"] == pytest.approx(20 / 35)
    joint["focus"] = 20
    assert not feedback.contrast(
        {"J": slow, "A": separate, "X": separate}, serial, joint
    )["forecast"]["focus_alone_insufficient"]


def test_no_fictitious_primary_shape_or_timing_coverage():
    row = FOCUS + [110, 0, 46, 90]
    assert review.operators([row], 110, 100, FOCUS)["focus"] == 90
    extra = ["MUL_MAT", "q5_K", 1024, 6144, 110, 0, 18, 53]
    observed = review.operators([row[:-1] + [42], extra], 110, 100, FOCUS)
    assert not observed["unique_leader"]
    for bad in (
        [row, row],
        [row[:-1] + [89]],
        [row[:-1] + [101]],
        [row[:4] + [55, 0, 46, 91]],
        [row[:-2] + [45, 99]],
        [row[:-2] + [True, 99]],
    ):
        with pytest.raises(ValueError):
            review.operators(bad, 110, 100, FOCUS)


@pytest.fixture(scope="module")
def observed():
    return {k: study.read(k) for k in ("stock", "profile", "receipts")}


def test_freeze_is_derived_before_first_holdout(observed):
    frames = observed["stock"]["waves"]
    fitted = model.fit(frames[:16], DESIGN)
    assert fitted == observed["stock"]["forecast"]
    assert fitted["update_from_holdout"] is False
    with pytest.raises(ValueError, match="stock panel"):
        model.fit(frames[16:32], DESIGN)
    wrong = {**fitted, "choice": "JJ" if fitted["choice"] != "JJ" else "SS"}
    with pytest.raises(ValueError, match="selection"):
        feedback.transfer(frames, wrong, DESIGN)
    runs = {k: observed[k] for k in ("stock", "profile")}
    timeline = deepcopy(observed["receipts"])
    study.checkpoints(runs, timeline)
    timeline["stock"][17][1] = timeline["stock"][18][1]
    with pytest.raises(ValueError, match="order"):
        study.checkpoints(runs, timeline)


def test_one_missing_cell_or_extra_observation_invalidates_budget(observed):
    stock = observed["stock"]
    for waves in (stock["waves"][:-1], stock["waves"] + [stock["waves"][0]]):
        with pytest.raises(ValueError, match="budget|stock panel"):
            feedback.transfer(waves, stock["forecast"], DESIGN)


@pytest.mark.parametrize(
    "damage",
    [
        "changed_slot",
        "wrong_order",
        "changed_callback",
        "changed_counters",
        "trace_inside_stock",
        "early_boundary",
        "wrong_arm",
        "wrong_answer",
    ],
)
def test_temporal_and_semantic_controls(observed, damage):
    w = deepcopy(observed["stock"]["waves"][0])
    tasks = plan.panel(0, 26, 0)
    ids = {t.key: [i + 1] * 26 for i, t in enumerate(tasks)}
    ref = {k: j["tokens"] for k, j in w["jobs"].items()}
    k = w["order"][6]
    if damage == "changed_slot":
        w["jobs"][k]["slot"] = 7
    if damage == "wrong_order":
        w["order"].reverse()
    if damage == "changed_callback":
        w["jobs"][k]["ticks"][0] = w["jobs"][w["order"][7]]["ticks"][0]
    if damage == "changed_counters":
        w["counts"]["calls"] += 1
    if damage == "trace_inside_stock":
        w["profile"] = [[]]
    if damage == "early_boundary":
        w["boundary"] = 1
    if damage == "wrong_arm":
        w["arm"] = "J"
    if damage == "wrong_answer":
        ref[k] = ref[k][:-1]
        assert review.validate_wave(w, (0, 26, 0, "A"), ids, ref, DESIGN) == {
            "errors": [k]
        }
        return
    with pytest.raises(ValueError):
        review.validate_wave(w, (0, 26, 0, "A"), ids, ref, DESIGN)


def test_whole_arm_scores_must_include_both_directions():
    data = {
        w: {
            "S": [{"worst": 1, "clear": False}] * 2,
            "J": [{"worst": 0.8, "clear": True}, {"worst": 1.2, "clear": False}],
        }
        for w in ("26", "55")
    }
    out = feedback.score([data, data], "JJ")
    assert out["hits"] == out["clear"] == 0 and out["regret"] == pytest.approx(0.2)
    assert feedback.score([data, data], "SJ")["hits"] == 2
