"""Protect the distinction between synthetic equivalence and measured speed."""

import json
from copy import deepcopy

import numpy as np
import pytest

from lab.portable_gpu import dream_expert_memory as memory

study = memory.study
cases, model, transfer = study.cases, study.model, study.transfer


def training():
    return memory.read("a6000-expert-gaps", transfer.GAPS)


def shifted():
    return memory.read("a6000-expert-extra", memory.EXTRA)


@pytest.fixture(scope="module")
def compact():
    _, refs, _ = cases.inputs("compact")
    return study.sealed()["compact.bin"], refs


def test_replay_enforces_all_receipts_and_denies_deployment():
    fixed, proof = study.host(study.sealed())
    assert proof["output_floats"] == 786432 and proof["guard_floats"] == 18912
    assert proof["cpu_processes"] == 8 and proof["device_processes"] == 0
    assert (
        proof["header"]["expert_tensors"] == 120
        and proof["routes"]["steps"] == [40] * 8
    )
    assert not proof["model_weights_used"] and not any(
        fixed[k] for k in study.p.plan.DENY
    )
    assert fixed["cases"]["compact"]["strides"]["ids"] == 256
    assert fixed["cases"]["padded"]["strides"]["bias"]
    assert all(0 < d["absolute_bound"] < 2**24 for d in fixed["cases"].values())


def test_archived_scope_cannot_sign_a_new_experiment_or_hide_another_edit(monkeypatch):
    stamp = study.collect.scope()
    historical = study.epyc_parent.scope(stamp)
    assert historical != stamp
    with pytest.raises(ValueError, match="archived"):
        study._current_scope({"scope": historical})
    assert study._current_scope({"scope": stamp}) == stamp
    name = "ironmule/ggml_engine.py"
    with pytest.raises(ValueError, match="unknown"):
        study.epyc_parent.scope({**stamp, name: "0" * 64})
    current, old, _ = study.epyc_parent.REVISIONS[name]
    monkeypatch.setitem(
        study.epyc_parent.REVISIONS, name, (current, old, ((3238, 3242, b""),))
    )
    with pytest.raises(ValueError, match="ancestor"):
        study.epyc_parent.scope(stamp)


@pytest.mark.parametrize("file", study.PINS)
def test_digest_rejects_modified_worker_receipt_or_binary(file):
    d = study.sealed()
    d[file] = d[file][:-1]
    with pytest.raises(ValueError):
        study.host(d)


@pytest.mark.parametrize(
    "fault",
    (
        "nan",
        "up",
        "gate",
        "fused",
        "guard",
        "truncate",
        "rotation",
        "wrong_slot",
        "peer",
    ),
)
def test_output_corruption_fails_without_digest_checks(compact, fault):
    raw, refs = compact
    a = np.frombuffer(raw, dtype="<f4").copy().reshape(4, 3, -1)
    if fault == "nan":
        a[0, 2, 64] = np.nan
    elif fault == "guard":
        a[3, 1, -1] = 0
    elif fault == "rotation":
        a[3] = a[2]
    elif fault == "wrong_slot":
        a[0, :, 64:576] = a[0, :, 576:1088]
    elif fault == "peer":
        a[1, :, 4160:8256] = a[1, :, 64:4160]
    elif fault == "truncate":
        a = a.flat[:-1]
    else:
        a[0, cases.OUTS.index(fault), 69] += 0.25
    with pytest.raises(ValueError):
        cases.parse(a.tobytes(), "compact", refs)


def test_stride_padding_and_actual_overlap():
    for m in cases.MODES:
        for route, count in zip(cases.ROUTES, (0, 4, 8, 8), strict=True):
            raw = cases.ids(m, route)
            cases.validate_ids(raw, m, route)
            view = np.frombuffer(raw, dtype="<i4").reshape((2, -1))
            assert len(set(view[0, :8]) & set(view[1, :8])) == count
            assert np.all(view[:, 8:] == -1)
            with pytest.raises(ValueError):
                cases.validate_ids(view[:, :8].tobytes(), m, route)
            with pytest.raises(ValueError):
                cases.validate_ids(raw[:-1] + b"\x00", m, route)


def test_aliased_high_weights_rejected():
    correct = memory.alias.expected()
    assert memory.review(correct)["high_slots_changed"] == [8, 4, 0, 0]
    with pytest.raises(ValueError):
        memory.review(study.sealed()["padded.bin"])


def test_archive_replay_keeps_one_device_and_two_targets():
    extra = shifted()
    proof = transfer.audit(training(), extra)
    assert proof["independent_devices"] == 1 and proof["arrival_waves"] == 2
    assert proof["all_contrasts"] and not proof["learning_promotion"]
    assert all(
        t["held"] != t["source"] and len(t["arrival"]["trials"]) == 6
        for t in proof["targets"]
    )
    r = memory.decision()
    assert not r["ids_measured"] and not r["causal"] and not r["gpu_correctness"]
    assert r["estimated_speedup"] is None
    assert not any(r[k] for k in study.p.plan.DENY)
    assert not r["proposal"]["execute"] and not r["proposal"]["allow_payment"]


def test_no_labels_leak_or_reselect_after_failure():
    samples = training()
    train, held = samples["44021"][0], samples["44117"][0]
    before = model.score(train, held)
    assert before["passed"] and len(before["mae_ns"]) == 13
    zero = {**held, "q5": train["q5"]}
    after = model.score(train, zero)
    assert before["estimate_ns"] == after["estimate_ns"]
    assert "ordinal" in after["failed_against"] and not after["passed"]
    extra = shifted()
    trial = extra["44117"]["arrival"][0]
    before = transfer.check(samples["44021"], trial)
    trial["q5"] = [0] * 40
    after = transfer.check(samples["44021"], trial)
    assert before["estimate_ns"] == after["estimate_ns"]
    assert not after["passed"] and "unchanged" in after["failed_against"]
    result, _ = study.diagnose(samples, extra)
    assert result["calibration"] is None and result["proposal"] is None


def test_missing_contrast_or_different_native_graph_rejected():
    data = training()
    extra = shifted()
    bad = deepcopy(extra)
    bad["44021"]["arrival"].pop()
    with pytest.raises(ValueError):
        transfer.audit(data, bad)
    extra["44117"]["within"][0]["indices"][0] += 1
    with pytest.raises(ValueError):
        transfer.audit(data, extra)
    data["44021"][0]["q5"][1] += 1
    with pytest.raises(ValueError):
        transfer.audit(data, shifted())


def test_calibration_abstains_outside_support_or_changed_capture():
    c = memory.decision()["calibration"]
    graph, archive = c["graph"], c["source"]
    low, high = c["q4_support_ns"]
    for gap in (low, high):
        result = study.predict(c, graph, archive, gap)
        assert not result["predicts_speedup"]
        assert (
            result["model_range_ns"][0]
            <= result["q5_ns"]
            <= result["model_range_ns"][1]
        )
    for gap in (low - 1, high + 1, True, float("nan"), None):
        assert study.predict(c, graph, archive, gap) is None
    assert study.predict(c, "other", archive, low) is None
    assert study.predict(c, graph, "other", low) is None
    assert study.predict(None, graph, archive, low) is None


def test_no_compiler_or_device_needed_to_reject_other_machine():
    with pytest.raises(ValueError):
        study.build.shape.inspect(b"GGUF")
    different = json.loads(study.sealed()["build.json"])
    different["device_executed"] = True
    with pytest.raises(ValueError):
        study.collect.design(different)
