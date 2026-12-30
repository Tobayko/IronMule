"""Contract checks for the one-shot CPU ablation. No synthetic measurements qualify."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lab.portable_gpu import dream_factor_review as review

model = review.model
worker = model.worker
plan = worker.plan


def test_panels_disjoint_and_orders_reversed_within_load():
    tasks, refs = plan.register()
    assert len(tasks) == len(refs) == 64
    for i in range(4):
        source = worker.admission(i, 7)
        assert [source["takes"][k] for k in source["arrival"]] == [0] * 7 + [4] * 9
        assert [int(t.key.split(".")[1]) for t in plan.tasks(i)].count(55) == 5
        assert set(worker.admission(i, 16)["takes"].values()) == {0}
    for subset in (plan.SCHEDULE[:4], plan.SCHEDULE[4:]):
        for load in (7, 16):
            a, x = [o for _, n, o in subset if n == load]
            assert a == x[::-1] and set(a[0] + a[-1]) == set("AX")
            assert set(a[1:-1]) == set(model.CANDIDATES)
    with pytest.raises(ValueError):
        worker.admission(0, 8)


class Runtime:
    def __init__(self):
        self.pair = [2, 2]
        self.seen = []
        self.refuse = False

    def llama_set_n_threads(self, ctx, a, b):
        if not self.refuse:
            self.pair = [a, b]

    def llama_n_threads(self, ctx):
        return self.pair[0]

    def llama_n_threads_batch(self, ctx):
        return self.pair[1]

    def decode(self, batch, outputs, **opts):
        self.seen.append(self.pair.copy())
        if opts.get("fail"):
            raise RuntimeError("native failure")
        return [1 for _ in outputs]


def engine():
    lib = Runtime()
    return SimpleNamespace(
        _threadpool=object(), ctx=object(), threads=2, L=lib, _decode_batch=lib.decode
    )


def batch(*positions):
    return SimpleNamespace(n_tokens=len(positions), pos=positions)


@pytest.mark.parametrize("arm", tuple(plan.CONFIG))
def test_settings_visible_on_calls_and_restored_even_on_exception(arm):
    e = engine()
    events = []
    a, b = plan.CONFIG[arm]
    original = e._decode_batch
    with worker.hook(e, [a, b], events):
        for inputs in (batch(0, 1), batch(4, 0, 1), batch(3, 3, 7)):
            e._decode_batch(inputs, [0])
            assert worker.read(e) == [2, 2]
        with pytest.raises(RuntimeError, match="native failure"):
            e._decode_batch(batch(0, 1), [0], fail=True)
        assert worker.read(e) == [2, 2]
    assert e.L.seen == [[a, a], [a, a], [b, b], [a, a]]
    assert len(events) == 3 and e._decode_batch == original


def test_refuse_silent_noop_or_pool_replacement():
    e = engine()
    with worker.hook(e, [1, 2], []):
        e.L.refuse = True
        with pytest.raises(ValueError, match="setting refused"):
            e._decode_batch(batch(0), [0])
        e._threadpool = object()
        with pytest.raises(ValueError, match="unexpected thread"):
            e._decode_batch(batch(0), [0])
    assert not e.L.seen


def test_phase_classification_rebuilds_mixed_members_and_enforces_readbacks():
    ids = {"a": [10, 20], "b": [30, 40, 50]}
    w = {
        "calls": [
            [0, 1, 7, "", ["a"], []],
            [0, 9, 16, "", ["a", "b"], []],
            [0, 18, 24, "", ["b"], []],
        ]
    }
    records = [
        [2, 1, [1, 1], [1, 1], 4],
        [4, 1, [1, 1], [1, 1], 5],
        [1, 0, [2, 2], [2, 2], 3],
    ]
    with patch.object(worker.audit.stream, "route", return_value={"a": 0, "b": 1}):
        assert worker.phases(w, ids, records, [1, 2]) == {
            "prefill": 4,
            "mixed": 5,
            "decode": 3,
        }
        for col, val in enumerate((3, 0, [2, 2], [1, 2], 8)):
            broken = deepcopy(records)
            broken[1][col] = val
            with pytest.raises(ValueError):
                worker.phases(w, ids, broken, [1, 2])
        with pytest.raises(ValueError):
            worker.phases(w, ids, records[:-1], [1, 2])


def test_single_regression_and_stricter_control_cannot_be_averaged():
    original = {
        "tokens": 80,
        "latest_end": 200,
        "jobs": {k: {"first": 100, "end": 200} for k in range(16)},
    }
    faster = deepcopy(original)
    faster["latest_end"] = 180
    for j in faster["jobs"].values():
        j.update(first=91, end=180)
    assert model.compare(faster, original)["no_loss"]
    x = deepcopy(original)
    x["jobs"][3]["first"] = 90
    margin = model.compare(faster, x)
    assert not margin["no_loss"] and margin["worst"] == pytest.approx(1 / 90)
    assert not model.compare(original, faster)["no_loss"]


def table():
    rows = []
    for panel, lead, order in plan.SCHEDULE:
        y = (0.3, -0.1, 0.2) if lead == 7 else (0.1, 0.5, -0.2)
        rows.append(
            {
                "panel": panel,
                "lead": str(lead),
                "order": order,
                "loss": dict(zip("PDB", y, strict=True)),
                "roles": {a: {"elapsed": (i + 1) * 10**9} for i, a in enumerate("PDB")},
            }
        )
    return rows


def test_held_leakage_and_posthoc_fit_fail():
    rows = table()
    frozen = model.fit(rows[:4])
    assert frozen["weight"] == 1 and frozen["orders"]["dream"] == {
        "7": "DBP",
        "16": "BPD",
    }
    decision = review.verdict(rows, frozen)
    assert decision["retire"] and not decision["selection_pass"]
    assert (
        decision["average"]["dream"]["regret"]
        == decision["average"]["load"]["regret"]
        == 0
    )
    assert not any(decision[k] for k in plan.p.plan.DENY)
    with pytest.raises(ValueError):
        model.fit(rows[4:])
    with pytest.raises(ValueError):
        model.estimate(rows, 0)
    modified = deepcopy(frozen)
    modified["orders"]["dream"]["7"] = "BDP"
    with pytest.raises(ValueError):
        review.verdict(rows, modified)
    rows[0]["loss"]["D"] = -0.2
    with pytest.raises(ValueError):
        review.verdict(rows, frozen)


def test_dual_budget_and_coordinate_rule():
    rows = table()
    fit = model.fit(rows[:4])
    probe = rows[4]
    contest = review.compete(probe, fit)["search"]
    assert contest["coordinate"]["trials"][0]["pair"] == "PD"
    assert contest["random"]["seconds"] == 4
    assert contest["random"]["regret"] == pytest.approx(0.1)
    probe["loss"]["P"] = -0.1
    assert (
        review.compete(probe, fit)["search"]["coordinate"]["trials"][0]["pair"] == "PB"
    )
    for bad in ("P", "PP", "PDB", "PA"):
        with pytest.raises(ValueError):
            review.race(probe, [bad])
    probe["roles"]["B"]["elapsed"] = plan.CAP + 1
    with pytest.raises(ValueError):
        review.compete(probe, fit)


def test_factorial_sign_and_interaction():
    assert review.contrasts({"A": 9, "X": 11, "P": 15, "D": 8, "B": 14}) == {
        "prompt_at_two": 5,
        "prompt_at_one": 6,
        "decode_at_two": -2,
        "decode_at_one": -1,
        "interaction": 1,
        "control_gap": -2,
        "both": 4,
    }


def test_duplicate_launch_after_reopen_and_foreign_history(tmp_path):
    with plan.p.locked(tmp_path) as db:
        with pytest.raises(ValueError):
            plan.ancestry(db)
        plan.p.claim(db, "factor_claim", {}, plan.p.plan.DENY, [])
    with plan.p.locked(tmp_path) as db, pytest.raises(ValueError, match="consumed"):
        plan.p.claim(db, "factor_claim", {}, plan.p.plan.DENY, [])


def test_reload_preserves_trial_choices_independent_of_json_object_order():
    import json

    rows = table()
    learned = model.fit(rows[:4])
    archived = json.loads(model.encode(learned))
    assert list(archived["orders"]) != list(learned["orders"])
    assert review.verdict(rows, archived) == review.verdict(rows, learned)


def test_earlier_finish_can_hide_a_slower_treated_interval():
    from lab.portable_gpu import dream_factor_onset as onset

    result = onset.split(45, 50, 5, 20)
    assert result == {
        "before_ns": -15,
        "after_ns": 10,
        "end_ns": -5,
        "masked_regression": True,
        "gain_predates_change": True,
    }
    assert not onset.split(40, 50, 20, 20)["gain_predates_change"]
    assert onset.split(50, 50, 10, 20)["masked_regression"]
    with pytest.raises(ValueError):
        onset.split(45, 50, 45, 20)


def test_treatment_boundary_requires_a_contiguous_verified_suffix():
    from lab.portable_gpu import dream_factor_onset as onset

    def role():
        w = {
            "arrival": ["k"],
            "kinds": {"k": "initial"},
            "takes": {"k": 0},
            "batches": 1,
            "route": [1, 2, 3],
            "counts": {},
            "polls": [],
            "jobs": {"k": {"slot": 0, "batch": 0, "worker": [[3, 7]], "terminal": 23}},
            "text": {"k": ["1"]},
            "calls": [[0, 1], [0, 6], [0, 12]],
        }
        return {
            "wave": w,
            "settings": [
                [2, 1, [2, 2], [2, 2], 2],
                [1, 0, [2, 2], [2, 2], 2],
                [1, 0, [2, 2], [2, 2], 2],
            ],
        }

    d, a = role(), role()
    with pytest.raises(ValueError):
        onset.pair(d, a)
    d["settings"][1][2:4] = [[1, 1], [1, 1]]
    with pytest.raises(ValueError):
        onset.pair(d, a)
    d["settings"][2][2:4] = [[1, 1], [1, 1]]
    assert onset.pair(d, a)["index"] == 1
    assert onset.pair(d, a)["valid_first_control"]
    for stamp in (6, 7):
        d["wave"]["jobs"]["k"]["worker"][0][0] = stamp
        late = onset.pair(d, a)
        assert (
            not late["valid_first_control"]
            and late["early_first_pairs"] == 0
            and not late["first_frame_credit"]
        )
    d["wave"]["jobs"]["k"]["worker"][0][0] = 24
    with pytest.raises(ValueError):
        onset.pair(d, a)
