"""Adversarial unit examples for the CPU observer. No library is loaded."""

import copy

import pytest

from lab.portable_gpu import dream_serving330 as build
from lab.portable_gpu import dream_serving331 as report
from lab.portable_gpu import dream_serving331_check as watch


def nodes(rows, begin=0):
    def line(node, worker):
        t = begin + 20 * node
        return [
            3,
            t,
            t + 2 + worker,
            t + 8 + worker,
            8 * rows - 5,
            1,
            1,
            0,
            0,
            0,
            8 * rows,
            1 + 20 * node,
            6 + 20 * node,
        ]

    return [[[line(i, w)] for w in (0, 1)] for i in range(6)]


def call(slots, rows, start, *, prefill=True):
    return {
        "prefill": prefill,
        "rows": rows,
        "slots": slots,
        "marks": [start, start + 10, start + 140, start + 150, start + 160],
        "ops": nodes(rows, start + 20) if prefill else [],
    }


def receipt():
    # The long prompt arrives first but gets slot 1. Its TTFT stays in caller order.
    return {
        "mode": 3,
        "order": [1, 0],
        "run": [10, 600],
        "process": [1, 960],
        "first": [194, 385],
        "finish": [592, 593],
        "calls": [
            call([1], 55, 20),
            call([0], 26, 210),
            call([0, 1], 2, 400, prefill=False),
        ],
        **dict.fromkeys(watch.KEYS, "a" * 64),
    }


def test_worker_union_respects_real_gaps_and_never_charges_overlap_twice():
    result = watch.measure(receipt(), (55, 26), 3)
    assert result["ns"]["first0"] == 184
    assert result["matrix"] == 84
    assert result["phases"]["matrix_dual"] == 60
    assert result["phases"]["matrix_single"] == 24
    assert result["phases"]["worker_ns"] == 120
    assert sum(result["phases"][k] for k in watch.PARTS) == 590
    sample = nodes(55, 20)
    sample[0][1][0][2:4] = [30, 33]
    parts, _ = watch.operations(sample, 55, 3, 10, 160)
    assert parts["matrix_dual"] == 25
    assert parts["matrix_single"] == 19
    assert parts["matrix_dual"] + parts["matrix_single"] == 44


def test_reordered_slot_wrong_output_unchecked_prefill_or_inactive_kernel_is_fatal():
    for path, value in (
        (("order", 0), 0),
        (("calls", 0, "slots"), [0]),
        (("first", 0), 400),
        (("finish", 1), 601),
        (("calls", 1, "marks", 0), 140),
        (("calls", 1, "rows"), 25),
        (("calls", 2, "ops"), nodes(2)),
        (("calls", 0, "ops"), []),
        (("calls", 0, "ops", 3, 1, 0, 10), 0),
        (("calls", 1, "ops", 1, 0, 0, 8), 1),
        (("calls", 0, "ops", 2, 0, 0, 12), True),
        (("mode",), True),
    ):
        row = receipt()
        target = row
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            watch.measure(row, (55, 26), 3)


def test_single_request_loss_vetoes_even_a_better_aggregate_in_either_order():
    old = watch.measure(receipt(), (55, 26), 3)
    test = copy.deepcopy(old)
    test["ns"] = {k: v - 3 for k, v in old["ns"].items()}
    test["ns"]["first0"] = old["ns"]["first0"] + 1
    slow = copy.deepcopy(old)
    slow["ns"] = {k: v + 5 for k, v in old["ns"].items()}
    for i, series in enumerate(([old, test, slow], [slow, test, old])):
        result = report.compare(2, 1, "M", i, series, {})
        assert result["misses"] == ["first0"]
        assert result["gain"]["min_slot"] < 0 < result["gain"]["first"]
    with pytest.raises(ValueError):
        report.overview([result, result])


def test_generator_preserves_independent_arms_and_refuses_a_foreign_policy():
    packet = {
        "adopt": False,
        "choices": [
            [1, [5280, 4704, 5856]],
            [2, [2694, 2402, 2994]],
            [3, [2080, 1872, 2278]],
        ],
        "gain": None,
        "gpu_effect": None,
        "isa": sorted(build.gen.baseline.cpu.ISA),
        "k": 2048,
        "m": 512,
        "projection": "Q4_K_8x8",
        "source": "42591cf016a986cc462058e803f86142e03d3c3d4cb44499582a2eac5bf021bf",
        "transfer": None,
        "width": 3,
        "workers": 2,
    }
    source = build.helpers(packet)
    assert source.startswith(build.gen.baseline.emit(packet).decode())
    for i in range(1, 4):
        assert source.count(build.gen.body(7, i)) == 1
    with pytest.raises(ValueError):
        build.helpers({**packet, "workers": 1})
    with pytest.raises(ValueError):
        build.generate(b"wrong upstream", packet)
    with pytest.raises(ValueError):
        report.forecast({}, {}, {})


def test_unequal_bounds_cannot_use_an_interval_after_the_earlier_delivery():
    from lab.portable_gpu import dream_envelope334 as sense

    row = receipt()
    n = (55, 26)
    obs = watch.measure(row, n, 3)
    before, eligible = sense.opportunities(row, n, obs, False)
    assert before == [42, 84] and eligible == 84
    free = sense.bounds(row, n, obs, "all_free")["ns"]
    assert free["first0"] == obs["ns"]["first0"] - 42
    assert free["first1"] == obs["ns"]["first1"] - 84
    assert free["finish0"] == obs["ns"]["finish0"] - 84
    assert free["wall"] == obs["ns"]["wall"] - 84
    assert sense.bounds(row, n, obs, "pair_free") == obs
    assert (
        sense.bounds(row, n, obs, "all_twice")["ns"]["first0"]
        == obs["ns"]["first0"] - 21
    )
    with pytest.raises(ValueError):
        sense.opportunities(row, n, {**obs, "ops": list(reversed(obs["ops"]))}, False)


def test_archive_refuses_repeats_gaps_and_length_ambiguity():
    from lab.portable_gpu import dream_serving332 as archive

    work = [i for stage, i, _ in archive.tags() if stage == "timed"]
    assert sorted(work) == list(range(12))
    assert tuple(i % 4 for i in work) == archive.ORDER
    assert [i // 4 for i in work] == [0] * 4 + [1] * 4 + [2] * 4
    wire = archive.pack(receipt())
    assert archive.unpack(wire) == receipt()
    for data in (wire + wire, wire[:-1], bytes(len(wire))):
        with pytest.raises(ValueError):
            archive.unpack(data)
    for data in (
        "{}\n{}\n",
        '{}\n{"exit-code":0}\n',
        '{}\n{"exit-code":0,"exit-code":0}\n',
    ):
        with pytest.raises(ValueError):
            archive._monitor(data)
