"""Private post-veto probes cannot install a winner or borrow a winner's reduction."""
from __future__ import annotations

import math

import pytest
from test_generation_bundle import _trial
from test_paired_watch import archive  # noqa: F401

from ironmule import dream, reduction_policy
from lab.portable_gpu import generation_bundle, veto_probe, width_probe
from tests.engine.test_kernel_prior import _study


def test_a_success_or_changed_transfer_cannot_trigger_recovery(archive, tmp_path):  # noqa: F811
    root, path = tmp_path / "study", tmp_path / "g1.zip"
    _trial(root, archive)
    digest = generation_bundle.pack(root, path)
    with pytest.raises(ValueError, match="unpromoted"):
        veto_probe.propose(path, digest)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        veto_probe.propose(path, digest)


@pytest.mark.parametrize("reference", [(256, 32.), (256, 33), "256,32", [256, 32], (256, True)])
def test_bad_calibration_control(reference):
    with pytest.raises(ValueError, match="control"):
        width_probe._unit([128, 128], [2], reference=reference)


def test_trigger_only_from_repeated_load_specific_first_token_losses():
    losses = [{"load": load, "metric": metric, "loss_at_least": loss} for load, metric, loss in (
        ("quality", "ttft_p50_ms", .2), ("aggregate", "ttft_p50_ms", .01), ("8", "output_tps", .01),
        ("2", "ttft_p50_ms", .12), ("16", "ttft_p50_ms", 0), ("4", "ttft_p50_ms", .02))]
    assert veto_probe._targets({"repeated_losses": losses}) == [2, 4]
    assert not veto_probe._sources([128, 128], [])


def test_two_independent_conditions_and_no_rounding_at_boundary(monkeypatch):
    weights = [0.] * 11
    # The proposal differs by -1 in log2(threads/256). Set the predicted cost explicitly.
    weights[1] = -math.log(.90)
    model = {"weights": weights, "shape": [128, 128], "replay": {"256x64": {"failures": 1}}}
    monkeypatch.setattr(reduction_policy, "next_trial", lambda *_: model)
    grids = _study(1, fast=(128, 128), four=(128, 128))
    veto = [{"shape": [256, 64]}]
    for row in grids[0]:
        if (row["threads"], row["parts"], row["rows"]) == (128, 128, 2):
            row["us"] = 1.96
    _, cells = veto_probe._decide(grids, veto, [2, 4])
    assert [r["selected"] for r in cells] == [False, True]
    weights[1] = 0.
    assert not veto_probe._decide(grids, veto, [4])[1][0]["selected"]
    model["replay"]["256x64"]["failures"] = 0
    with pytest.raises(ValueError):
        veto_probe._decide(grids, veto, [4])


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library unavailable")
def test_real_dream_does_not_repeat_a_failed_reduction():
    g = _study(1, fast=(256, 64), four=(256, 64))[:1]
    result, _ = veto_probe._decide(g, [{"shape": [256, 64], "status": "veto", "passed": False, "seconds": 1.}], [2, 4])
    assert result["shape"] not in ([256, 32], [256, 64]) and result["training_rows"] == 90
    assert result["replay"]["256x64"]["failures"] == 1


def test_both_probes_use_default_control_and_share_the_same_kernels():
    units = veto_probe._sources([128, 128], [2, 4])
    assert units["candidate"].replace(b"return rows == 2 || rows == 4;", b"return false;") == units["control"]
    for raw in units.values():
        assert b"im_threads = use_probe ? 128 : 256;" in raw and b"im_parts = use_probe ? 128 : 32;" in raw
        assert b"ironmule_reduce_cuda" not in raw and b"ironmule_reduce_set" not in raw
        assert b"size_t(rows)*128*sizeof(im_key)" in raw
