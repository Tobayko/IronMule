"""Guard against attributing pre-intervention timing differences to a new policy."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_native98_transfer as transfer


def test_preexisting_loss_is_reported_without_rewriting_observations():
    def arm(name, x, y):
        return {
            "arm": name,
            "wave": {
                "calls": [[0, 2], [0, 20]],
                "route": ["one", "two"],
                "jobs": {
                    k: {"worker": [[t, 0]]} for k, t in zip("xy", (x, y), strict=True)
                },
            },
            "events": [["A"], ["C" if name == "L" else "A"]],
        }

    block = [arm("L", 11, 26), arm("A", 10, 27), arm("X", 12, 24)]
    before = deepcopy(block)
    result = transfer.beforehand(block, "L")
    assert (
        result["first_losses_before_after"] == {"A": [1, 0], "X": [0, 1]}
        and block == before
    )
    block[2]["wave"]["calls"][1][1] = 11
    with pytest.raises(ValueError):
        transfer.beforehand(block, "L")


def test_actual_two_client_veto_is_outside_the_paired_template():
    rows = transfer.history.load()
    study = next(r for r in rows if r["observation"] == transfer.LATEST)
    observed = study["rounds"][0]
    assert study["watcher"] == "veto" and observed["order"] == "A,B,AA"
    bad = next(r for r in observed["pairs"]["B"] if r["wave"] == 14)
    assert bad["prefill_delta"] == [0, 0, 0]
    assert (
        max(bad["ttft_ms"]) == observed["performance"]["2"]["ttft_p95_ms"]["candidate"]
    )
    assert (
        max(bad["latency_ms"])
        == observed["performance"]["2"]["latency_p95_ms"]["candidate"]
    )
    assert all(transfer.m.review.worker.mode_for(k, 298) == "A" for k in "BCLS")
