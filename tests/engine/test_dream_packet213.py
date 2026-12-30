"""Regression cases for exclusion, row order and false strict passes."""

import json

import pytest

from lab.portable_gpu import dream_packet213 as plan
from lab.portable_gpu import dream_packet214 as gate
from lab.portable_gpu import dream_packet214_worker as monitor
from lab.portable_gpu import dream_packet215 as study

PICKS = bytes(range(8)) * 52


def test_source_and_plans():
    source = plan.source()
    assert monitor.sha(source) == monitor.build.SOURCE
    assert b"ggml_gemm_q4_K_8x8_q8_K" in source and b"asm volatile" in source
    for case in range(72):
        batches = list(plan.triples(case))
        assert {k for a, _, k in batches if a == "P"} == {"APA", "PAA"}
        assert {k for a, _, k in batches if a == "B"} == {"ABA", "BAA"}
        assert len(batches) == 4


def test_superseded_stream_cannot_train_or_be_retried():
    with pytest.raises(ValueError, match="retired"):
        monitor.build.execute(None, None, None, "fit", None, None, None)
    with pytest.raises(ValueError, match="excluded transport"):
        gate.parse(b"", "fit", b"", b"", direct=True)
    for name in ("fit", "check"):
        with pytest.raises(ValueError, match="excluded calibration"):
            study.measurements(b"", name, b"", b"")
    assert "fit" not in monitor.PHASES
    with pytest.raises(ValueError, match="foreign archive"):
        list(plan.cases(b"", b"", "blind"))


def status():
    first = {
        "child-pid": 987,
        **{k + "-namespace": i + 1 for i, k in enumerate(monitor.NS)},
    }
    return json.dumps(first).encode() + b'\n{"exit-code":0}\n'


@pytest.mark.parametrize(
    ("code", "orphans"), [(0, [-9]), (0, [0]), (1, []), (False, [])]
)
def test_orphan_or_parent_failure_invalidates_success_receipt(code, orphans):
    with pytest.raises(ValueError, match="unclean"):
        monitor.validate(status(), code, orphans)


@pytest.mark.parametrize(
    "old,new",
    [
        (b'"exit-code":0', b'"exit-code":false'),
        (b'"exit-code":0', b'"exit-code":1'),
        (b'"exit-code":0', b'"exit-code":1,"exit-code":0'),
        (b'"net-namespace"', b'"ignored"'),
        (b"987", b"1"),
        (b'{"exit-code":0}\n', b""),
    ],
)
def test_monitor_authenticates_the_whole_boundary(old, new):
    assert monitor.validate(status(), 0, [])["child-pid"] == 987
    with pytest.raises(ValueError):
        monitor.validate(status().replace(old, new), 0, [])


def test_same_expert_counts_do_not_guarantee_same_destinations():
    a = gate.work(PICKS, 0)
    b = gate.work(bytes(reversed(PICKS)), 0)
    c = gate.work(PICKS, 1)
    assert a[2] == b[2] == c[2] == 104 and a[1] != b[1] and a[1] == c[1]
    assert len({a[0], b[0], c[0]}) == 3


def synthetic(monkeypatch):
    monkeypatch.setattr(plan, "cases", lambda *_: [(5, 52, 1, "B", PICKS)])
    check, path, groups = gate.work(PICKS, 1)
    fields = [5, 52, 1, 0, 66, check, 100, 900]
    for lane in (0, 1):
        fields.extend(
            [1 + lane, lane, groups, 0, groups, path, 122, 222, 124, 800, 860, 801]
        )
    return fields


def replay(row):
    raw = ("T " + " ".join(map(str, row)) + "\nQ 1\n").encode()
    return gate.parse(raw, "check", b"", b"", direct=True)


@pytest.mark.parametrize(
    "index", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 21, 24, 25, 30]
)
def test_raw_receipts_reject_reassignment_and_missing_work(monkeypatch, index):
    row = synthetic(monkeypatch)
    assert replay(row)[0]["rows"][0]["parallel"] == 800
    row[index] = 0 if row[index] else 7
    with pytest.raises(ValueError):
        replay(row)


def group(outer):
    rows = []
    for arm, _, seq in plan.triples(0):
        for role in seq:
            for _ in range(2):
                value = 100 if role == "A" else 70
                rows.append(
                    {
                        "trial": len(rows),
                        "arm": role,
                        "wall": value,
                        "parallel": outer if role == arm else 110,
                        "aligned": [value - 1, value],
                        "observed": [value - 1, value],
                        "unexplained": [0, 1],
                    }
                )
    return {"case": 0, "slot": 0, "n": 52, "packets": 49, "rows": rows}


def test_parallel_envelope_can_veto_faster_worker_times():
    tests = study.compare(group(111))
    assert all(t["checks"]["strict_direction"] == -1 and not t["strict"] for t in tests)
    assert all(t["strict"] for t in study.compare(group(90)))


def test_both_slots_both_orders_and_both_ablations_required():
    rows = study.compare(group(90))
    complete = [*rows, *[{**t, "case": 1, "slot": 1} for t in rows]]
    model = {a: {"constant": "1", "coefficient": "0"} for a in study.ARMS}
    assert study.score(complete, model)["B"]["robust"] == 1
    complete[0] = {**complete[0], "strict": False}
    assert study.score(complete, model)["B"]["robust"] == 0
    for subset in (rows, complete[:-1], complete + [rows[0]]):
        with pytest.raises(ValueError):
            study.score(subset, model)
