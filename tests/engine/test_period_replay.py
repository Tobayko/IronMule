"""Audit host counts independently of the unexported synthetic scalar buffers."""

import json

import pytest

from lab.portable_gpu import dream_period_replay as replay


def test_rebuild_outputs_and_preserve_scope():
    payload = replay.DATA.read_bytes()
    report = replay.replay(payload)
    assert report["summary"]["groups"] == 52
    assert report["summary"]["compared"] == 352256
    assert report["summary"]["baseline"]["checked_weights"] == 4194304
    assert report["summary"]["delta"]["issued"] == -4096
    assert report["summary"]["delta"]["body"] == 0
    assert report["summary"]["delta"]["global_input"] == 0
    assert sum(report["faults"].values()) == 42
    assert report["performance"] is None
    assert not report["eligible"] and not report["gpu_measured"]
    with pytest.raises(ValueError):
        replay.replay(payload[:-1])


def test_reject_swapped_streams_and_bad_reference_even_with_valid_lengths():
    raw = json.loads(replay.DATA.read_bytes())
    kind, cases = next(replay.fixtures())
    batch = raw["batches"][0]
    view = replay._trace(raw["threads"]["reader"][kind], "reader", kind)
    truths = tuple(replay.oracle.operand(c)[1] if c.width else b"" for c in cases)
    swapped = {**batch["reader"], "digest": batch["control"]["digest"]}
    for info, expected in ((swapped, truths), (batch["reader"], truths[::-1])):
        with pytest.raises(ValueError, match="original worker bytes"):
            replay._recover(view, info, cases, expected, changed=True)
