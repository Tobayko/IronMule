"""Contracts for the isolated prefill study. No synthetic timing grants a permit."""

from copy import deepcopy

import pytest

from ironmule.prefill_feedback import lesson
from lab.portable_gpu import dream_inner105_check as watch
from lab.portable_gpu import dream_inner105_codegen as gen
from lab.portable_gpu import dream_inner105_family as family
from lab.portable_gpu import dream_inner105_guard as guard
from lab.portable_gpu import dream_inner105_profile as base


def families():
    return [
        {
            "seed": s,
            "width": w,
            "calls": [[w * 2, 1000]] + [[2, 100]] * 11,
            "wave_ns": 2500,
            "nodes": [
                ["MUL_MAT", "q8_0", 2048, 8192, w * 2, 1, 0, 4, 500],
                ["MUL_MAT_ID", "q4_K", 2048, 512, 8, w * 2, 0, 6, 400],
            ],
        }
        for s, w in family.CASES
    ]


def test_refuse_unreplicated_or_unavailable_target():
    flags = {
        "avx512_vnni",
        "avx512f",
        "avx512bw",
        "avx512dq",
        "avx512vl",
        "f16c",
        "fma",
        "avx2",
    }
    data = families()
    design = gen.plan(data, flags)
    assert design["rows"] == 4 and design["pairs"] == 4
    with pytest.raises(ValueError):
        gen.plan(data, flags - {"avx512_vnni"})
    with pytest.raises(ValueError, match="changed SGEMM"):
        gen.generate(b"foreign", data, flags)
    data[-1]["nodes"][1][-1] = 500
    assert family.decide(data)["max_candidates"] == 0
    with pytest.raises(ValueError):
        gen.plan(data, flags)
    data[-1]["nodes"][1][-1] += 1
    with pytest.raises(ValueError, match="overlap"):
        family.decide(data)


def test_separate_native_clock_and_thread_work():
    calls = [{"kind": "P" if i < 12 else "D", "slots": [14, 15]} for i in range(24)]
    row = {
        "target": 7,
        "wave": {"calls": calls, "end": 2400},
        "batches": [
            [i * 100, i * 100 + 80, i * 100 + 1, i * 100 + 79, 151] for i in range(24)
        ],
        "groups": [[7, 695, 789]],
        "nodes": [["MUL_MAT", "q8_0", 2048, 8192, 110, 1, 0, 4, 70]],
    }
    clocks = base.account(row)
    assert sum(clocks["parts"].values()) == 2400
    assert clocks["pair_ns"] == 94 and clocks["process_batch_ns"] == 151
    row["groups"][0][2] = 801
    with pytest.raises(ValueError, match="overlap"):
        base.account(row)


def test_untrusted_signed_byte_never_enters_new_dot():
    block = bytes([128] * 2 + list(range(32)))
    assert guard.python_scan(block, 1, 1) == 1
    assert guard.python_scan(block[:-1] + bytes([128]), 1, 1) == 0
    assert guard.python_scan(block, 129, 1) == 0


def probe():
    size = 3491840
    record = {
        "calls": 22,
        "changed": 22,
        "verified": size,
        "mismatch": 0,
        "fallback": 0,
        "ns": 8,
        "values": size,
        "nonfinite": 0,
    }
    return {
        "workers": [record, record.copy()],
        "ordinal": 7,
        "process_ns": 18,
        "ns": 10,
    }


@pytest.mark.parametrize(
    "key,bad",
    [
        ("calls", 21),
        ("changed", 21),
        ("fallback", 1),
        ("mismatch", 1),
        ("verified", 3491839),
        ("nonfinite", 1),
        ("ns", 11),
        ("values", 3491840.0),
        ("changed", True),
    ],
)
def test_no_declared_dispatch_or_partial_check(key, bad):
    pair = probe()
    watch._validate_pair(pair, "verify", 110, 7)
    pair["workers"][1][key] = bad
    with pytest.raises(ValueError):
        watch._validate_pair(pair, "verify", 110, 7)


def contrasts():
    result = []
    for i in range(4):
        for tag in ("A", "B", "AA", "B", "A", "AA"):
            result.append(
                {
                    "inputs": str(i),
                    "case": [i, 55, 0],
                    "arm": tag,
                    "pair": {"ns": 70 if tag == "B" else 80},
                    "wave_ns": 190 if tag == "B" else 200,
                    "requests": [[75, 110], [90, 175]]
                    if tag == "B"
                    else [[85, 120], [100, 180]],
                }
            )
    return result


def test_a_hidden_per_request_loss_vetoes_a_faster_pair():
    rows = contrasts()
    clean = watch.compare(rows)
    assert not clean["veto"] and not clean["adopt"]
    rows[1]["requests"][0][0] = 86
    report = watch.compare(rows)
    assert report["orders"][0]["losses"] == ["first_0"]
    assert report["veto"] and not report["adopt"]
    feedback = lesson(report, 0.12)
    assert feedback["pair_gain_cases"] == 4 and feedback["clock_pass_cases"] == 3
    assert feedback["selection_prior"] is feedback["device_transfer"] is None
    assert feedback["pause_identical_trials"] and not feedback["cause_confirmed"]
    invalid = deepcopy(report)
    invalid["orders"].pop()
    with pytest.raises(ValueError):
        lesson(invalid, 0.12)


def test_second_control_and_reverse_order_are_mandatory():
    rows = contrasts()
    rows[-1]["pair"]["ns"] = 69
    assert watch.compare(rows)["veto"]
    with pytest.raises(ValueError):
        watch.compare(rows[:-1])
    rows[-3], rows[-2] = rows[-2], rows[-3]
    with pytest.raises(ValueError):
        watch.compare(rows)


def test_saved_operand_ablation_includes_preparation_and_two_references():
    from lab.portable_gpu import dream_inner105_ablation as screen

    # Faster multiplication can be outweighed by panel assembly.
    rows = [
        [
            *entry,
            5 if entry[-1] == 2 else int(entry[-1] == 1),
            9 if entry[-1] == 2 else 11,
            8192 * 110,
        ]
        for entry in screen.schedule()
    ]
    result = screen.assess(rows)
    assert not result["all_net"] and all(
        x["compute_faster"] for x in result["contrasts"]
    )
    assert not result["adopt"] and result["inference_gain"] is None
    with pytest.raises(ValueError):
        screen.assess(rows[:-1])
    rows[3][-1] -= 1
    with pytest.raises(ValueError):
        screen.assess(rows)


def test_bound_on_pair_scratch_and_partial_hardware_trace():
    from lab.portable_gpu import dream_pack106_check as check

    pair = probe()
    pair["ordinal"] = 5
    for worker in pair["workers"]:
        worker.update(calls=4, changed=4, verified=57 * 8192 * 4, values=57 * 8192 * 4)
    check._validate_pair(pair, "verify", 114, 5)
    for n, index in ((110, 5), (114, 7)):
        with pytest.raises(ValueError):
            check._validate_pair(pair, "verify", n, index)
    pair["workers"].pop()
    with pytest.raises(ValueError):
        check._validate_pair(pair, "verify", 114, 5)
