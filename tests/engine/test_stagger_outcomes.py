"""Arrival grouping must not pool the two best individual waves into a fake control."""
import pytest

from lab.portable_gpu.stagger_outcomes import _compare

TOKENS = {k: [62, 9] for k in ("A", "B", "AA")}
ENDS = {"A": [500., 150.], "AA": [555., 95.], "B": [510., 110.]}


@pytest.mark.parametrize(("groups", "kind"), [([[7, 9]], "partial"), ([[16, 0]], "full"),
                                              ([[7, 0], [9, 0]], "multiple")])
def test_same_arm_for_pooled_reference_and_one_record_per_order(groups, kind):
    result = _compare(groups, ENDS, TOKENS)
    assert result["dispatch"] == kind and result["wave_delta_ms"] == [10., 15.]
    # Both single waves regress but B still beats both complete controls.
    assert result["pooled_output_gain"] == pytest.approx(650 / 620 - 1)
    result = _compare(groups, dict(ENDS, AA=[520., 95.]), TOKENS)
    assert result["pooled_reference"] == "AA" and result["pooled_output_gain"] < 0


@pytest.mark.parametrize("groups", [[], [[0, 16]], [[7, 8]], [[16, -1], [1, 0]], [[True, 15]]])
def test_no_imagined_arrivals(groups):
    with pytest.raises(ValueError):
        _compare(groups, ENDS, TOKENS)


@pytest.mark.parametrize("bad", [{"A": [False, 99.]}, {"B": [0., 10.]}, {"AA": [123., float("nan")]},
                                 {"A": [float("inf"), 99.]}, {"C": [99., 100.]}, {"B": [100.]}])
def test_both_waves_must_be_measured_in_all_arms(bad):
    with pytest.raises(ValueError):
        _compare([[7, 9]], ENDS | bad, TOKENS)


def test_refuse_different_output_lengths():
    with pytest.raises(ValueError):
        _compare([[7, 9]], ENDS, dict(TOKENS, AA=[61, 10]))
