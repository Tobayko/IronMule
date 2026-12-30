"""Differentiate router scores from changed experts or a downstream coincidence."""

import pytest

from lab.portable_gpu import dream_output_branch as branch


def signature(visible):
    keys = [
        "ffn_moe_logits-3",
        "ffn_moe_probs-3",
        "ffn_moe_weights_norm-3",
        "ffn_moe_out-3",
        "ffn_out-3",
        "l_out-3",
        "result_norm",
    ]
    if visible:
        keys.append("result_output")
    return {
        "delta": {"all": [], "last": [], "edge": [], "head": keys},
        "matched_width": True,
        "prefix_equal": True,
        "control": True,
        "sibling": True,
        "wide_changes": visible,
        "different": visible,
        "repair": visible,
        "narrow_changes": visible,
    }


@pytest.mark.parametrize("visible", [False, True])
def test_hidden_result_survives_matching_final_logits(visible):
    x = signature(visible)
    assert branch.classify(x) == ("visible" if visible else "hidden")
    x["delta"]["head"].insert(3, "ffn_moe_down-3")
    assert branch.classify(x) == "other_branch"


@pytest.mark.parametrize(
    "changed", ["sibling", "control", "prefix_equal", "matched_width"]
)
def test_failed_reciprocal_controls_override_signature(changed):
    x = signature(True)
    x[changed] = False
    assert branch.classify(x) == "unresolved_controls"


def test_reject_numerical_coincidence_wrong_source_and_forged_decision():
    x = signature(True)
    x["repair"] = False
    assert branch.classify(x) == "other_branch"
    x = signature(False)
    x["delta"]["head"].reverse()
    assert branch.classify(x) == "other_branch"
    with pytest.raises(ValueError):
        branch.derive({"forecast_passed": True}, {})
