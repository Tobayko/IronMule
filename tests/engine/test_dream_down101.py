"""V101 tests on dispatch safety, assignment coverage and held-out selection."""

import copy
import os
from pathlib import Path

import pytest

from ironmule import decision_feedback as feedback
from lab.portable_gpu import dream_down101_build as build
from lab.portable_gpu import dream_down101_review as review

study, host = review.study, review.host
cuda = build.gen


@pytest.mark.parametrize(
    "n,j,ntj,blocks,eff",
    [(26, 8, 282, 4512, 99), (55, 8, 311, 4976, 98), (298, 16, 405, 6480, 98)],
)
def test_every_whole_tile_owns_two_complete_k_blocks(n, j, ntj, blocks, eff):
    assert cuda.geometry(n) == (j, ntj, blocks, eff)
    assert 8 * n == j * (ntj - 256)
    for b in range(blocks):
        begin, end = b * ntj * 16 * 2 // blocks, (b + 1) * ntj * 16 * 2 // blocks
        assert end == begin + 2 and begin % 2 == 0
        assert divmod(begin // 2, ntj) == divmod(b, ntj)


@pytest.mark.parametrize("n", [True, 0, 1, 2, 29, 52, 81, 149, 298.0])
def test_unqualified_prefill_and_decode_are_not_exposure(n):
    with pytest.raises(ValueError):
        cuda.geometry(n)


def test_drift_fails_before_emission():
    with pytest.raises(ValueError, match="changed CUDA header"):
        cuda.generate(b"foreign", {}, "both")
    with pytest.raises(ValueError, match="profile"):
        cuda.design({"totals": {}})
    with pytest.raises(ValueError, match="unknown ablation"):
        cuda.condition({}, "extra")
    with pytest.raises(ValueError):
        build.native(bytes(256))


@pytest.mark.parametrize("n", [26, 55, 298])
def test_real_ownership_rule_even_with_concentrated_experts(n):
    ids = bytes(range(8)) * n
    _, row, counts = host.packet(("copy", 0), 1, ids)
    width = 16 if n == 298 else 8
    assert row["live"] == 8 * ((n + width - 1) // width)
    assert row["active_blocks"] + counts[3] == row["blocks"]
    with pytest.raises(ValueError):
        host.packet(("copy", 0), 1, bytes(len(ids)))
    with pytest.raises(ValueError):
        host.packet(("copy", 0), 1, ids[:-1])


def test_live_work_checks_both_expert_rank_and_address():
    one = bytes(range(8)) * 26
    two = one[:8][::-1] + one[8:]
    left, right = (host.packet(("mixed", 0), 0, v)[1] for v in (one, two))
    assert left["live"] == right["live"] and left["specs"] == right["specs"]
    assert left["routes"] != right["routes"] and left["dest"] != right["dest"]


def test_compiler_inputs_pinned_independently():
    root = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not root:
        pytest.skip("pinned upstream tree unavailable")
    raw = cuda.lab._headers(Path(root))[cuda.lab.TARGET]
    assert cuda.sha(raw) == cuda.PIN
    assert cuda.sha((Path(root) / "ggml" / cuda.UNIT).read_bytes()) == cuda.SOURCE
    assert host.sha(host.HOST.read_bytes()) == host.PROBE
    for name, pin in build.FIXTURES.items():
        assert cuda.sha(Path(build.__file__).with_name(name).read_bytes()) == pin


def test_held_pair_excluded_from_all_its_shapes_and_layers():
    data = [(("mixed", i), n, [0.25 * i] * 3) for i in range(2) for n in (26, 55)]
    # Omitting just one row would permit the other length to leak the outcome.
    from unittest.mock import patch

    original = study.predict
    counter = []

    def inspect(rows, case, n, rule):
        if len(rows) < len(data):
            assert all(k != case for k, _, _ in rows) and len(rows) == 2
            counter.append(1)
        return original(rows, case, n, rule)

    with patch.object(study, "predict", inspect):
        result = study.fit(data)
    assert len(counter) == 12 and result["rule"] == "size"
    with pytest.raises(ValueError):
        study.predict(data, ("copy", 0), 298, "layer")


def test_predictions_and_decisions_can_disagree():
    a = feedback.audit(
        [
            ("a", "1", [0.9, 0.8, 0.1], [0.84, 0.86, 0.1], [1, 0.7, 0.7]),
            ("b", "2", [0.6, 0.5], [0.6, 0.5], [0.6, 0.5]),
        ]
    )
    assert a["opposite_effects"] and not a["rank_change"] and not a["adopt"]
    x = a["rows"][0]
    assert x["failure"] == "misranked" and x["forecast_margin"] == pytest.approx(0.02)
    assert x["chosen_bias"] + x["winner_underestimate"] == pytest.approx(
        x["regret"] + 0.02
    )
    assert feedback.inspect([0, 1], [0.5, 0.5], [1, 0])["failure"] == "tie_break"
    assert feedback.inspect([1, 1], [0, 1], [0, 1])["failure"] is None


def test_avoid_duplicate_credit_and_weighting_large_prompt_groups_twice():
    one = ("mixed", "a", [0, 1], [1, 0], [0, 1])
    two = ("copy", "b", [0, 1], [0, 1], [1, 0])
    extra = ("mixed", "c", *one[2:])
    assert feedback.audit([one, two, extra])["decision_gain"] == 0
    for batch in ([one], [one, extra], [one, two, copy.deepcopy(two)]):
        with pytest.raises(ValueError):
            feedback.audit(batch)


@pytest.mark.parametrize(
    "bad",
    [[0, True], [0, -1], [0, 2], [0, float("nan")], [0, float("inf")], [0], [0, 0, 1]],
)
def test_bounded_and_matched_feedback(bad):
    with pytest.raises(ValueError):
        feedback.inspect([0, 1], bad, [1, 0])


def test_forged_receipt_and_multi_launch_are_rejected():
    with pytest.raises(ValueError):
        host.verify(b"512 150\n", [(b"", {}, [0] * 5)])
    with pytest.raises(ValueError):
        build.verify_launch("j16", [[16, 405, 1, 405, 16, 42048]] * 42)
