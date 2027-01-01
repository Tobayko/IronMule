"""An elapsed total and a plausible answer are insufficient execution evidence."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import recurrent_assessment as audit
from lab.portable_gpu import recurrent_bounds as bounds
from lab.portable_gpu import recurrent_followup as transfer
from lab.portable_gpu import recurrent_panel as p
from lab.portable_gpu import recurrent_review as r
from lab.portable_gpu.recurrent_replay import anchored, cuts, replay


def raw_record():
    terms = [2, 4, 9]
    return {"elapsed": 1000, "calls": [[1, 200, 3, 1], [355, 485, 1, 1], [610, 881, 1, 1]],
            "engine_steps": 3, "groups": 0,
            "verification": {"steps": 0, "proposed": 0, "accepted": 0, "rollbacks": 0, "paused": 0},
            "rows": [{"key": "query", "prompt": sha(encode([1, 5, 6])), "length": 3, "first": 240, "stop": 930,
                      "tokens": terms, "reason": "eos", "answer": "24", "correct": True, "arrival": 0}]}


def verify(raw):
    tok = SimpleNamespace(n_vocab=10, eos_token_ids=[9], decode=lambda seq: "".join(map(str, seq)))
    task = p.paired.Task("query", "irrelevant", "24", 8)
    r._result(raw, tok, [task], [[1, 5, 6]], 0, p.design("calibration"), False, [9])


def test_serial_work_is_counted_once_and_end_marker_does_not_inflate_output():
    raw = raw_record()
    verify(raw)
    assert audit.accounting(raw) == {"prefix": 0, "prefill": 199, "decode": 401, "other": 400}
    m = audit.metrics([raw])
    assert m["tokens"] == 2 and m["correct"] == 1
    assert m["ttft_max_ms"] == 240 / 1e6 and m["latency_p95_ms"] == 930 / 1e6


@pytest.mark.parametrize("damage", ["early", "late", "truncated", "double-eos", "bad-grade",
                                    "overlap", "call", "position", "identity", "counter", "invented"])
def test_witness_rejects_unearned_results(damage):
    raw = raw_record()
    row, = raw["rows"]
    if damage == "early":
        row["stop"] = 870
    if damage == "late":
        row["first"] = 480
    if damage == "truncated":
        row["tokens"].pop()
    if damage == "double-eos":
        row["tokens"][0] = 9
    if damage == "bad-grade":
        row["answer"] = "23"
    if damage == "overlap":
        raw["calls"][1][0] = 175
    if damage == "call":
        raw["calls"][0][2] = 1
    if damage == "position":
        row["arrival"] = 1
    if damage == "identity":
        row["prompt"] = "0" * 64
    if damage == "counter":
        raw["engine_steps"] = 4
    if damage == "invented":
        raw["verification"]["accepted"] = True
    with pytest.raises(ValueError):
        verify(raw)


def test_losing_one_extreme_to_only_the_second_control_is_visible():
    a, b, aa = (raw_record() for _ in range(3))
    b["rows"][0]["first"] = 225
    aa["rows"][0]["first"] = 220
    ex = {"name": "unknown", "order": 0, "inputs": [[1, 5, 6]], "lead": 0, "A": a, "B": b, "AA": aa}
    for arm in (a, b, aa):
        verify(arm)
    verdict = audit.comparison(ex)
    assert verdict["identical"] and set(verdict["reject"]) == {
        "no-intervention", "AA/ttft_p50_ms", "AA/ttft_p95_ms", "AA/ttft_max_ms"}
    # Even perfect grades cannot mask a changed sequence with the same decoded answer.
    other = deepcopy(ex)
    other["B"]["rows"][0]["tokens"][0] = 3
    assert "token-or-stop" in audit.comparison(other)["reject"]


def test_independent_replay_reports_the_repeated_prefix_and_the_real_timing_boundaries():
    plan = transfer.design()
    rows = [[1] * 12 + [i, 5] for i in range(4)]
    outputs = [[4, 7] for _ in rows]
    checks = []
    for arm in ("B", "C", "D"):
        obs = replay(rows, outputs, [3] * 4, 0, plan, 2, 6, [7], policy=plan["fanout"][arm])
        checks.append(obs)
    b, c, d = checks
    assert b["first"] == d["first"] == [1, 1, 2, 2] and c["first"] == [0, 0, 1, 1]
    assert b["shapes"] == [[12, 0], [4, 2], [4, 2], [4, 4]]
    assert d["shapes"] == [[48, 0], *b["shapes"][1:]]
    assert c["shapes"] == [[28, 2], [28, 2], [4, 4]]
    assert b["prefix"][0]["copies"] == 3 and not d["prefix"][0]["copies"] and c["prefix"] == []
    assert cuts([[(0, 0), (1, 1)], [(3, 2), (4, 3)]], rows, plan["fanout"]["B"]) == {}
    assert anchored([1, 2, 3, 5, 1, 2, 3, 6], [1, 2, 3], (0, 0), 3) == (0, 0)


def test_cpu_bound_sweeps_calls_once_and_excludes_work_before_a_late_arrival():
    raw = raw_record()
    extra = {**raw["rows"][0], "arrival": 400, "first": 508}
    raw["rows"].append(extra)
    sample = bounds.clock(raw)
    assert sample["client"][1]["first"] == {"total": 108, "other": 23, "prefill": 0, "decode": 85}
    assert sample["limits"]["decode"]["covered_ns"] == 401
    assert sample["limits"]["prefill"]["covered_ns"] == 199
    assert sample["limits"]["decode"]["measured_gain"] is None
    raw["calls"][1][0] = 126
    with pytest.raises(ValueError):
        bounds.clock(raw)


def test_even_an_infinitely_fast_decoder_cannot_fix_the_initial_prompt():
    a, b, aa = (raw_record() for _ in range(3))
    b["rows"][0]["first"] += 50
    aa["rows"][0]["first"] += 20
    ex = {"A": a, "B": b, "AA": aa, "order": 0, "name": "pair"}
    result = bounds.diagnose(ex)
    cutoff = (50 * 1_000_000 + 198) // 199
    assert result["required_reduction_ppm"]["ttft"] == {"prefill": cutoff, "decode": None}
    assert result["required_reduction_ppm"]["latency_and_ttft"]["prefill"] == cutoff


def test_parallel_percentiles_reorder_under_the_intervention():
    def trace(*pairs):
        return {"client": [{"first": {"total": n, "prefill": p}} for n, p in pairs]}

    # Once the old tail passes 70, request two becomes the new tail.
    controls = trace((65, 65), (65, 65), (65, 65))
    arms = {"A": controls, "B": trace((90, 90), (70, 10), (15, 0)), "AA": controls}
    assert bounds.minimum(arms, "prefill", ("first",)) == 500_000
