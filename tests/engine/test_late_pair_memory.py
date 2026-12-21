"""Reconcile the additional four-way experiment with two pinned studies and both measured orders."""
import json
import shutil
from copy import deepcopy

import pytest
from test_early_watch import trial as early_trial  # noqa: F401
from test_late_pair_watch import VETO, _catch, trial  # noqa: F401
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_packet_memory import _observation
from test_packet_watch import trial as packet_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_recovery_study import inputs  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import native_trial  # noqa: F401

from ironmule import experience, load_memory
from ironmule._experience_store import encode, sha
from lab.portable_gpu import (
    generations,
    late_pair_history,
    load_advice,
    odd_feedback,
    recovery_study,
    wave_watch,
)


def _record(receipt):
    orders = []
    for period in receipt["rounds"]:
        arm = _candidate(period)
        candidate = _observation(dict(receipt, rounds=[period]))
        data = wave_watch.late_pair_report(arm, receipt["scope"])
        candidate["4"].update(**data, prefill_pairs=8, grouped=16, ungrouped=0, incompletely_grouped_waves=0)
        orders.append({"arrivals": {"B": candidate}})
    return {"orders": orders, "reasons": [], "qualified": True}


def test_real_catch_required_on_four_way_wave_to_accept_candidate_summary(trial):  # noqa: F811
    data = _record(trial)
    with pytest.raises(ValueError):
        load_memory._early_status(data, True, packet=True, late=True)
    load_memory._early_status(dict(data, reasons=[VETO], qualified=False), True, packet=True, late=True)
    _catch(_candidate(trial["rounds"][0]))
    data = _record(trial)
    load_memory._early_status(data, True, packet=True, late=True)
    for late in (False, None):
        with pytest.raises(ValueError):
            load_memory._early_status(data, True, packet=True, late=late)
    for change in ({"late_pair_enabled": 1}, {"late_pair_catches": [1, 0, 0, 0]},
                   {"late_pair_checks": [True, 0, 0, 0]}, {"late_pair_checks": [1, 0, 0, 0]},
                   {"late_pair_calls": [1, 2, 2, 2]}, {"late_pair_rows": [596] * 3},
                   {"late_pair_rows": [596, 596, 298, 596]}, {"late_pair_extra": True},
                   {"grouped": 15}, {"prefill_pairs": 7}, {"incompletely_grouped_waves": 1}):
        altered = deepcopy(data)
        # A valid first order must not mask corrupt data in the other order.
        altered["orders"][1]["arrivals"]["B"]["4"].update(change)
        with pytest.raises(ValueError):
            load_memory._early_status(altered, True, packet=True, late=True)


def test_offline_order_must_equal_the_recorded_watcher_receipt(trial, monkeypatch):  # noqa: F811
    from lab.portable_gpu import early_history, paired_watch

    _catch(_candidate(trial["rounds"][0]))
    observation = paired_watch.judge(trial)["observation"]
    monkeypatch.setattr(early_history, "_verdict", lambda a, t, r, h: h.append(observation))
    record = _record(trial)
    load_advice._check_recovery(trial, {}, record, [])
    for arm in record["orders"]:
        arm["arrivals"]["B"]["4"]["late_pair_catches"].reverse()
    with pytest.raises(ValueError):
        load_advice._check_recovery(trial, {}, record, [])


@pytest.fixture
def independent(inputs, monkeypatch):  # noqa: F811
    args, _base, calls = inputs
    older = args.prior_study.parent / "older"
    older.mkdir()
    for name in (*recovery_study.load_advice._BUNDLES, "mixed.json"):
        shutil.copyfile(args.prior_study.with_name(name), older / name)
    data = json.loads(args.prior_study.read_bytes())
    old = json.loads(args.prior_study.with_name("audit.json").read_bytes())
    old["restart"]["progress"]["retry_at_ns"] = 100
    (older / "audit.json").write_bytes(encode(old))
    data["transfers"]["audit.json"] = sha(encode(old))
    args.four_study = older / "measurement.json"
    args.four_study.write_bytes(encode(data))
    args.four_sha256 = sha(encode(data))

    def derive(path, source, current, digest, store, prior, *, report):
        assert report is True
        assert path == args.four_study and current == args.prior_study and digest == prior["source"]
        memory = experience.Memory(store / "load-advice")
        entry, = memory.entries(kind=odd_feedback.KIND)
        earlier = memory.append("offline.fixture.v1", {"source": source}, {"serving_authorized": False})
        hint = {"source": source, "current": digest, "studies": 2, "orders": 2}
        memory.append(late_pair_history.KIND, entry["scope"], {"advice": hint, "serving_authorized": False},
                      dependencies=[earlier, entry["id"]])
        return hint

    monkeypatch.setattr(late_pair_history, "_proposal", derive)
    return args, calls


def test_both_pins_mandatory_after_restart_and_on_every_rebind(independent):
    args, calls = independent
    restart = deepcopy(args)
    expected = generations.binding(args)
    assert expected["runtime"]["late_pair_advice"]["source"] == args.four_sha256
    assert generations.binding(args) == expected == generations.binding(restart)
    assert calls == [args.prior_sha256] * 2
    for name in ("audit.json", "mixed.json", "measurement.json", "last.zip", "g1.zip"):
        path = args.four_study.with_name(name)
        saved = path.read_bytes()
        path.write_bytes(saved + b"x")
        with pytest.raises(ValueError):
            generations.binding(args)
        path.write_bytes(saved)
    args.four_sha256 = args.four_study = None
    with pytest.raises(ValueError):
        generations.binding(args)


@pytest.mark.parametrize("key", ["four_study", "four_sha256", "prior_study", "prior_sha256"])
def test_partial_or_repeated_history_does_not_establish_a_study(independent, key):
    args, _ = independent
    with pytest.raises(ValueError):
        generations.binding(type(args)(**{**vars(args), key: None}))
    args.four_sha256, args.four_study = args.prior_sha256, args.prior_study
    with pytest.raises(ValueError):
        generations.binding(args)


def test_abstain_when_earlier_observations_do_not_recur(independent, monkeypatch):
    args, _ = independent
    monkeypatch.setattr(late_pair_history, "_proposal", lambda *_, **kw: None)
    with pytest.raises(ValueError, match="no repeatable"):
        generations.binding(args)


def test_explained_four_way_abstention_is_remembered_but_not_activated(independent, monkeypatch):
    args, _ = independent

    def decline(path, source, current, digest, store, prior, *, report):
        memory = experience.Memory(store / "load-advice")
        entry, = memory.entries(kind=odd_feedback.KIND)
        previous = memory.append("offline.fixture.v1", {"source": source}, {"serving_authorized": False})
        hint = {"source": source, "current": digest, "observations": [[[False, False]] * 3] * 2}
        memory.append(late_pair_history.KIND, entry["scope"], {"advice": hint, "serving_authorized": False},
                      dependencies=[previous, entry["id"]])
        return hint if report else None

    monkeypatch.setattr(late_pair_history, "_proposal", decline)
    base = generations.binding(args)
    rt = base["runtime"]
    assert rt["late_pair_abstention"]["source"] == args.four_sha256
    assert "packet_dispatch" in rt and "late_pair_dispatch" not in rt and "late_pair_advice" not in rt
    args.action, args.four_study, args.prior_study = "rollback", None, None
    assert generations.binding(args) == base


@pytest.mark.parametrize("both", [False, True])
def test_missing_historical_inputs_allow_only_a_local_withdrawal(independent, both, tmp_path):
    args, calls = independent
    if not both:
        args.four_sha256 = args.four_study = None
    expected = generations.binding(args)
    del args._study_review
    args.prior_study.unlink()
    if both:
        args.four_study.unlink()
    args.prior_study = args.four_study = None
    for action in ("learn", "serve", "status"):
        args.action = action
        with pytest.raises(ValueError):
            generations.binding(args)
    args.action = "rollback"
    assert generations.binding(args) == expected
    assert len(calls) == 1
    invalid = deepcopy(args)
    invalid.four_sha256 = "d" * 64
    with pytest.raises(ValueError):
        generations.binding(invalid)
    foreign = deepcopy(args)
    foreign.state = tmp_path / "separate"
    current = experience.Memory(args.state / "review/load-advice")
    imported = experience.Memory(foreign.state / "review/load-advice")
    assert imported.import_file(current.export(tmp_path / "foreign.zip")) > 0
    with pytest.raises(ValueError):
        generations.binding(foreign)
