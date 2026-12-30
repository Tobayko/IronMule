"""Private counterfactuals must fail closed even when the last token agrees."""

from copy import deepcopy

import numpy as np
import pytest

from lab.portable_gpu import dream_prefill_collect as study
from lab.portable_gpu import dream_prefill_search as search

audit = search.audit
obs = audit.obs


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("clone", [0, 1])
def test_split_preserves_every_original_position_and_output(joint, clone):
    first = list(range(55))
    second = list(range(80, 106))
    calls = audit.w.calls([first, second], "joint" if joint else "serial", clone)
    assert [len(c) for c in calls] == ([52, 29] if joint else [55, 26])
    assert [r[:2] for part in calls for r in part if r[2] == 0] == [
        (v, v) for v in first
    ]
    assert [r[0] for part in calls for r in part if r[2] == 1] == (
        first[:26] if clone else second
    )
    assert [i for i, r in enumerate(calls[0]) if r[3]] == ([25, 51] if joint else [54])
    assert [i for i, r in enumerate(calls[-1]) if r[3]] == [28 if joint else 25]


def test_both_threads_must_confirm_exact_expert_threshold():
    ids = np.array([0] * 7 + [255] * 8 + [33] * 17, dtype="u1")
    pair = np.zeros((2, 256), dtype=int)
    pair[:, [0, 255, 33]] = [-7, 8, 17]
    assert obs.check_calls(ids, 2, 1, pair) == list(pair[0])
    with pytest.raises(ValueError, match="dispatch"):
        obs.check_calls(ids, 2, 2, pair)
    pair[1, 255] = -8
    with pytest.raises(ValueError, match="dispatch"):
        obs.check_calls(ids, 2, 1, pair)


def test_wrong_rank_is_a_miss_and_a_false_positive_at_equal_total():
    ids = np.arange(8)[None, :]
    a, b = np.full(8, 7), np.full(8, 7)
    a[6] = 8
    v = audit.layer_scores(ids, a, b, True, "04")
    assert v["changed"] == v["predicted"] == v["missed"] == v["spurious"] == 1
    assert v["errors"]["8"] == 2
    assert audit.layer_scores(ids, a, b, True, "40")["errors"]["8"] == 0
    assert audit.layer_scores(ids, a, b, False, "40")["missed"] == 1
    with pytest.raises(ValueError, match="rank mask"):
        audit.layer_scores(ids, a, b, True, "0040")


def test_bit_mask_keeps_sign_of_zero_and_rank_in_later_token():
    x = np.zeros((2, 8, 2048), dtype="<f4")
    y = x.copy()
    y[0, 0, 9] = -0.0
    y[1, 7, -1] = 0.1
    assert obs.mismatch(x, y) == "0180"


def test_no_identifiability_without_variation_or_under_ties():
    train = {"positions": 10, "changed": 0, "errors": {"7": 1, "8": 0, "9": 0}}
    assert not search.fit(train)
    assert not search.fit({**train, "changed": 10})
    assert search.fit({**train, "changed": 1}) == [8, 9]


def test_query_policy_never_reads_more_than_four_distinct_cases():
    def read(mask):
        assert len(log) < 4 and mask not in log
        log.append(mask)
        return {"loss": 1, "first": [1, "down"]}

    for method in search.POLICIES:
        log = []
        assert search.consult(method, read) == log and len(log) == 4 and log[0] == 7
        if method == "first_difference":
            assert log == [7, 5, 0, 3]


def test_all_random_orders_and_equal_size_optima_are_preserved():
    cells = {m: {"loss": 1, "stable": False, "first": None} for m in range(8)}
    assert not search.compare(cells)["identifiable"]
    for i in [3, 0, 5]:
        cells[i] = {"loss": 0, "stable": True, "first": None}
    result = search.compare(cells, cells)
    assert result["best"] == [3, 5]
    assert result["random"] == {
        "orders": 210,
        "successful": 150,
        "first_hit": [0, 60, 50, 40],
    }
    assert result["methods"]["transfer"]["order"] == [7, 5, 3, 0]


def test_control_cannot_drop_or_reorder_a_negative_second_repeat():
    data = [
        {
            "key": list(k),
            "reverse": False,
            "ends": [
                {"first": ["a" * 64] * 4, "second": ["b" * 64] * 2} for _ in range(2)
            ],
            "max_abs": [0.0] * 4,
            "same_argmax": [True] * 4,
        }
        for k in audit.w.panels(False)
    ]
    data.extend([{**r, "reverse": True} for r in data[::-1]])
    assert len(audit.index(data, False)) == 8
    bad = [deepcopy(row) for row in data]
    bad[-1]["ends"][1]["second"][1] = "c" * 64
    with pytest.raises(ValueError, match="unstable"):
        audit.index(bad, False)
    with pytest.raises(ValueError, match="counterbalance"):
        audit.index(data[:-1], False)


def test_no_automatic_service_or_repeat():
    plan = study.plan()
    assert len(plan["jobs"]["reader"]) == 24 and len(plan["jobs"]["stock"]) == 8
    assert not any(plan[k] for k in study.p.plan.DENY)
    assert not (plan["time_comparison"] or plan["gpu"] or plan["service_change"])


def test_a_missed_cache_prediction_or_rank_blocks_the_mechanism():
    from lab.portable_gpu import dream_prefill_verdict as v

    def example(mode, mask):
        changes = mode == "joint" and bool(mask & 1)
        outcome = audit.layer_scores(
            np.arange(8)[None, :],
            np.full(8, 7),
            np.full(8, 8),
            changes,
            "ff" if changes else "00",
        )
        return {
            "first": [0, "down"] if changes else None,
            "scores": [outcome],
            "endpoints": [False, False, changes, changes],
            "cache": [changes, False],
            "stable": not changes,
        }

    cases = {key: example(*key[2:]) for key in audit.w.panels(True)}
    assert v.mechanism(cases)["copy_mechanism_supported"]
    case = cases[44021, "copy2", "joint", 7]
    case["cache"] = [False, False]
    assert not v.mechanism(cases)["copy_mechanism_supported"]
    case["cache"] = [True, False]
    case["scores"][0]["errors"]["8"] = 1
    assert not v.mechanism(cases)["copy_mechanism_supported"]
    case["scores"][0]["errors"]["8"] = 0
    cases[44117, "tail2", "joint", 0]["scores"] = []
    assert not v.mechanism(cases)["copy_mechanism_supported"]
    with pytest.raises(ValueError, match="incomplete"):
        v.mechanism({})


def test_loader_refuses_an_extra_library_even_when_hashes_are_expected(
    tmp_path, monkeypatch
):
    from lab.portable_gpu import dream_prefill_isolation as iso

    monkeypatch.setattr(iso, "EXPECTED", {"libggml-cpu": audit.sha(b"1")})
    p = tmp_path / "libggml-cpu.so.1"
    p.write_bytes(b"1")
    (tmp_path / "libggml-cpu.so").symlink_to(p)
    iso.check_folder(tmp_path)
    (tmp_path / "libggml-cpu.so.2").write_bytes(b"1")
    with pytest.raises(ValueError, match="library tree"):
        iso.check_folder(tmp_path)


def test_loader_refuses_a_mixed_image_before_any_new_work(tmp_path):
    from lab.portable_gpu import dream_prefill_isolation as iso

    for k in iso.EXPECTED:
        img = tmp_path / (k + ".so.1")
        img.write_bytes(b"different")
        (tmp_path / (k + ".so")).symlink_to(img)
    with pytest.raises(ValueError, match="altered"):
        iso.check_folder(tmp_path)


def test_missing_declared_history_never_reissues_worker(tmp_path):
    from lab.portable_gpu import dream_prefill_isolation as iso

    with pytest.raises(ValueError, match="missing"):
        iso.collect(tmp_path, tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "isolated").exists()


def test_equal_endpoints_cannot_hide_a_prefill_only_error():
    from lab.portable_gpu import dream_prefill_verdict as v

    raw = {}
    for mask in [7, 0]:
        raw[1, "copy2", "joint", mask] = {
            "ends": [{"first": [mask] * 2 + [3, 4], "second": [5, 6]}]
        }
    raw[1, "copy2", "serial", 7] = raw[1, "copy2", "joint", 7]
    summary = v.preservation(raw, {(1, "copy2", "joint", 0): {"stable": True}})
    assert summary[0]["stable"]
    assert summary[0]["versus_stock"] == {
        "final_prompt": True,
        "decode_first": [False, False],
        "decode_second": [False, False],
    }


def test_no_selector_adoption_from_perfect_two_seed_replay():
    from lab.portable_gpu import dream_prefill_verdict as v

    checks = {
        "serial_invariant": True,
        "fallback_invariant": True,
        "copy_mechanism_supported": True,
    }
    fit = {
        "unique": True,
        "checks": [{"sensitivity_tested": True, "error_range": [0, 0]}] * 3,
    }
    result = v.learn({"mechanism": checks, "book": {"count_model": fit}})
    assert not any(result[k] for k in study.p.plan.DENY)
    assert not any(
        result[k]
        for k in (
            "timing_eligible",
            "quality_measured",
            "service_change",
            "adopt_selector",
            "gpu",
        )
    )
    assert not result["followup"]["execute"] and result["followup"]["max_plans"] == 1


def test_a_partial_fit_does_not_send_dream_back_to_the_same_control():
    from lab.portable_gpu import dream_prefill_verdict as v

    checks = {
        "serial_invariant": True,
        "fallback_invariant": True,
        "copy_mechanism_supported": True,
    }
    fit = {
        "unique": True,
        "checks": [{"sensitivity_tested": False, "error_range": [0, 0]}] * 3,
    }
    result = v.learn({"mechanism": checks, "book": {"count_model": fit}})
    assert (
        result["followup"]["action"]
        == "seek_discriminating_counts_without_reusing_panels"
    )
    assert not result["repeat"]
