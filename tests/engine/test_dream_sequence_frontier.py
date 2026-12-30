"""Preserve nonterminal discrepancies and stop at earlier divergences."""

import pytest

from lab.portable_gpu import dream_sequence_frontier as frontier


def pair():
    return [
        {
            "calls": [{"stage": [True] * 3, "edge": True} for _ in range(n)],
            "prefill": [True] * n,
            "decode": [True, True],
        }
        for n in (2, 1)
    ]


def test_new_location_keeps_intermediate_and_last_logits_separate():
    p = pair()
    p[0]["prefill"][0] = False
    p[1]["prefill"][0] = False
    assert frontier.narrow(p) == ("output_interval", [[0, 0, False], [1, 0, True]])


def test_late_cache_mismatch_overrides_early_logit_difference():
    p = pair()
    p[0]["prefill"][0] = False
    p[1]["calls"][0]["edge"] = False
    assert frontier.narrow(p) == ("earlier_path", [])


def test_decode_only_discrepancy_invalidates_prompt_localization():
    p = pair()
    p[1]["decode"][-1] = False
    assert frontier.narrow(p) == ("decode_difference", [])


def test_missing_stream_cannot_count_as_exact():
    with pytest.raises(ValueError, match="both streams"):
        frontier.narrow(pair()[:1])
