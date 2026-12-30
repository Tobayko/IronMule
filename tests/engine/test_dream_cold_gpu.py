"""Accounting and falsification tests independent of the private CUPTI ZIP."""

import json
from collections import Counter

import pytest

from lab.portable_gpu import dream_cold_gpu as cold


def test_reject_unpinned_capture_even_on_second_read(monkeypatch, tmp_path):
    path = tmp_path / "capture"
    path.write_bytes(b"not the verified capture")
    with pytest.raises(ValueError, match="archive digest"):
        cold.analyze(path)
    monkeypatch.setattr(cold.delta, "verify_archive", lambda _: cold.delta.analyze())
    with pytest.raises(ValueError, match="archive digest"):
        cold.analyze(path)


def test_tie_is_not_a_win_and_negative_deltas_must_remain_signed():
    tied = cold._bounds({"a": 8, "b": 2, "c": -2})
    assert tied["gap_ns"] == 8
    assert tied["minimum_families"] == 2
    assert tied["single_family_can_beat"] is False
    assert tied["max_saving_fraction_must_exceed"] == 0.8
    assert cold._bounds({"a": 8, "b": 2})["minimum_families"] is None
    assert cold._bounds({"a": 8, "b": 2, "c": -3})["single_family_can_beat"] is True


def test_tile_switch_and_pair_only_assumption_do_not_inflate_shared_savings():
    j8, gdn = cold.prompt.SYMBOL + "(...)", cold.delta.VECTOR
    wide = "void mul_mat_q<(ggml_type)8, 112, false>(...)"
    narrow = "void mul_mat_q<(ggml_type)8, 64, false>(...)"
    fix = "void mul_mat_q_stream_k_fixup<(ggml_type)8, 112, false>(...)"
    pair = [Counter({j8: ns, gdn: 5, wide: 9, fix: 2}) for ns in (30, 31)]
    single = [Counter({j8: 25, gdn: 2, narrow: 7, "void unary_gated_op_kernel()": 1})]
    prior = {
        "pair": {"calls": 2, "mean_gdn_ns": 5, "mean_kernel_ns": 46.5},
        "single": {"calls": 1, "mean_gdn_ns": 2, "mean_kernel_ns": 35},
    }
    reference = {
        "pair": {"groups": 2, "sum_ns": 61},
        "single": {"groups": 1, "sum_ns": 25},
    }
    result = cold._contrast(pair, single, prior, reference)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["pair_kernel_ns"] == [46, 47]
    assert result["families"]["mul_mat_q:8"]["difference_ns"] == 2
    shared = result["shared_savings"]
    assert shared["gap_ns"] == 11.5
    assert shared["largest_delta"] == cold.J8
    assert shared["gap_if_all_mmq_free_ns"] == 2
    assert shared["gap_if_best_family_free_ns"] == 6
    assert shared["minimum_families"] == 4
    assert result["by_exact_symbol"]["largest_delta"] == wide
    assert result["by_exact_symbol"]["minimum_families"] == 2
    assert result["pair_only"]["j8_fraction_must_exceed"] == 11.5 / 30.5
    assert result["pair_only"]["families_with_cost_above_gap"] == [cold.J8]
    reference["pair"]["sum_ns"] += 1
    with pytest.raises(ValueError, match="independent projections"):
        cold._contrast(pair, single, prior, reference)


def test_tail2_remains_two_singles_and_unexpected_52_is_rejected():
    symbols = [[cold.delta.VECTOR, [32, 1, 8], [32, 4, 1]]]
    batches = []
    for idx, n in enumerate((55, 26), start=1):
        symbols.append([cold.prompt.SYMBOL + "(...)", [256 + n, 8, 1], [32, 8, 1]])
        events = [[i, 1, 0] for i in range(30)] + [[i + 30, 1, idx] for i in range(39)]
        batches.append({"prompt": n, "decode": 0, "logits": 1, "events": events})
    wave = {"batches": batches, "symbols": symbols}
    assert set(cold._calls(wave, "tail2")) == {55, 26}
    batches.append({"prompt": 52, "decode": 0, "logits": 2})
    for release in ("tail2", "7+9"):
        with pytest.raises(ValueError, match="unexpected pair"):
            cold._calls(wave, release)
    batches.pop()
    batches[1]["decode"] = 1
    with pytest.raises(ValueError, match="prefill marker"):
        cold._calls(wave, "tail2")
    batches[1]["decode"] = 0
    symbols[2][1][0] += 1
    with pytest.raises(ValueError, match="J8 geometry"):
        cold._calls(wave, "tail2")
