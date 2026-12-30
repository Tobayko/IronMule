"""Synthetic time lines check causal attribution independently of the model."""

import pytest

from lab.portable_gpu import dream_prompt_path as ledger


def test_busy_union_counts_two_simultaneous_workers_just_once(monkeypatch):
    monkeypatch.setattr(ledger.nodes, "COUNT", 2)

    def row(op, a, b):
        return [op, "f32", 0, 0, 0, 0, 0, 0, 0, a, b, a, b, 0, 0]

    workers = [
        {"graph": [row("GATED_DELTA_NET", 2, 12), row("SSM_CONV", 16, 20)]},
        {"graph": [row("GATED_DELTA_NET", 3, 10), row("SSM_CONV", 20, 23)]},
    ]
    summary = {
        "elapsed": {"other": 17, "native_other": 3, "wrapper": 5},
        "cpu": {"other": 24},
        "two": {"other": 7},
    }
    wall, two, cpu, _ = ledger._partition({"workers": workers}, 0, summary)
    assert wall["op/GATED_DELTA_NET"] == 10 and cpu["op/GATED_DELTA_NET"] == 17
    assert sum(wall.values()) == 25 and two["op/SSM_CONV"] == 0
    summary["elapsed"]["other"] += 7
    with pytest.raises(ValueError):
        ledger._partition({"workers": workers}, 0, summary)


def test_second_prompt_and_decode_receive_no_credit_for_first_response(monkeypatch):
    # The earlier request is at original index 0, after the stable sort
    # and rotation of two unmatched prompt lengths (55 and 26).
    ledger0 = ledger.audit
    assert tuple(ledger0.CASES[2]) == (55, 26)
    order, slots = ledger0.check.layout(ledger0.CASES[2])
    assert [order[s[0]] for s in slots[:2]] == [0, 1]
    calls = [
        {
            "slots": slots[i],
            "rows": n,
            "marks": [t, t + 1, t + 11, t + 11, t + 12],
            "prefill": i < 2,
        }
        for i, (t, n) in enumerate(((101, 55), (121, 26), (141, 2)))
    ]
    item = {
        "calls": calls,
        "first": [114, 134],
        "finish": [157, 158],
        "run": [100, 160],
    }
    report = {
        "ns": {
            "wall": 60,
            "first0": 14,
            "first1": 34,
            "finish0": 57,
            "finish1": 58,
            "prefill": 20,
        },
        "trace": [{}, {}, {}],
        "outer": 24,
        "checks": 6,
        "cpu": 50,
    }
    monkeypatch.setattr(ledger0, "measure", lambda *_: report)
    monkeypatch.setattr(
        ledger, "_partition", lambda _, i, s: ({f"x{i}": 10}, {}, {}, {})
    )
    result = ledger.paths(item, 2)
    a, b = result["clients"]
    assert a["elapsed_work_before_first"] == {"x0": 10}
    assert b["elapsed_work_before_first"] == {"x0": 10, "x1": 10}
    assert [a["before_ns"], b["before_ns"]] == [1, 21]
    assert sum(a["parts"]) == sum(b["parts"]) == sum(result["work"].values()) == 60
    assert result["work"]["decode/x2"] == 10
    item["first"][1] = 150
    with pytest.raises(ValueError):
        ledger.paths(item, 2)
