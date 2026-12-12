"""Simulate the W4 tuning ABI and exercise the real race, dispatch writer and disk cache on CPU."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from ironmule import w4_kernels as wk
from ironmule.ggml_engine import kg_token_mask
from tests.engine.test_w4_kernels import FakeCuda


def test_all_measured_width_subsets_expand_to_exact_dispatch_masks():
    # Widths 1 to 8 each own one bit. Each larger measured tile owns a full byte.
    widths = (*range(1, 9), 16, 24, 32)
    for subset in range(1 << len(widths)):
        enabled = [width for i, width in enumerate(widths) if subset & (1 << i)]
        expected = bytes([subset & 0xff, *(0xff if w in enabled else 0 for w in (16, 24, 32))])
        assert kg_token_mask(enabled) == int.from_bytes(expected, "little"), enabled


def test_noisy_rechecks_use_the_correct_split_and_bound_nonzero_outputs():
    import ctypes

    import numpy as np

    rng = np.random.default_rng(216)
    for b in (1, 8, 9, 16, 17, 24, 25, 32):
        ref = rng.standard_normal((b, 64))
        # A spurious first-place time, a bad final result, a stable split and a slower reserve.
        samples = {1: [.01, 7., 8.], 2: [1., 1., 1.], 4: [2., 2.1, 2.2], 8: [4.]}
        calls = Counter()

        def measure(handle, variant, width, split, reps, us, y):
            output = np.ctypeslib.as_array((ctypes.c_float * ref.size).from_address(y)).reshape(ref.shape)
            index = calls[split]
            scale = 1.01 if split == 2 and index == 2 else .99
            output[:] = ref * (1. + scale * wk.ERROR_BOUND)
            us._obj.value = samples[split][index]
            calls[split] += 1
            return 0

        measured = []
        winner = wk._race(SimpleNamespace(im_w4_measure=measure), None, [(0, s) for s in samples],
                          {"B": b, "N": 64}, 20, ref, measured)
        assert calls == {1: 3, 2: 3, 4: 3, 8: 1}
        assert winner["ksplit"] == 4 and winner["us"] == 2.1
        assert winner["rel_err"] == pytest.approx(.99 * wk.ERROR_BOUND, abs=1e-7)
        assert [r["ksplit"] for r in measured if r["rel_err"] > wk.ERROR_BOUND] == [2]


def test_failed_width_cannot_be_revived_by_a_larger_width_in_the_same_tile(monkeypatch):
    # Measure every width first, then leave holes for same-tile interpolation.
    lanes = [(kind, tile, 0) for kind in (12, 14) for tile in range(1, 5)]
    attempts = Counter()
    failures = {12: {1, 7, 9, 15, 17, 23, 25, 31}, 14: {3, 8, 11, 16, 19, 24, 27, 32}}

    def sample(variant, split, y):
        code, _, _ = lanes[variant]
        _, b, _ = cuda.calls[-1]
        attempts[code, b] += 1
        if b in failures[code] and attempts[code, b] == 3:
            y[-1] = 1.0  # one wrong output on the last confirmation
        return 2.0, 0

    cuda = FakeCuda(monkeypatch, lanes, sample)
    for widths in (tuple(range(32, 0, -1)), (32, 1, 8, 16, 17, 19, 24)):
        attempts.clear()
        result = wk.tune("fake", None, tokens=widths, ksplits=(1,))
        assert set(attempts.values()) == {3}
        active = set()
        for line in wk.table_lines(result).splitlines():
            code, n, k, b, variant, split = map(int, line.split())
            assert (code, b) not in active
            active.add((code, b))
            assert (n, k, split) == (64, 1024, 1)
            assert lanes[variant] == (code, (b + 7) // 8, 0)
        expected = set()
        for code in failures:
            for b in range(1, 33):
                if b in widths and b in failures[code]:
                    continue
                if any(w in widths and w not in failures[code] for w in range(b, 8 * ((b + 7) // 8) + 1)):
                    expected.add((code, b))
        assert active == expected


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    cuda = FakeCuda(monkeypatch, [(12, 1, 0)], lambda *_: (1.0, 0))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    identity = {"cc": "90", "driver": "D", "nvcc": "C", "devices": [{"uuid": "gpu", "cc": "90"}]}
    monkeypatch.setattr(wk, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(wk, "compute_capability", lambda: "90")
    monkeypatch.setattr(wk, "fingerprint", lambda: dict(identity))

    def build(out, arch):
        path = out / "kernel"
        path.write_bytes(b"fixture")
        return path

    monkeypatch.setattr(wk, "build", build)
    return cuda, identity, lambda: wk.ensure(str(model), tmp_path / "cache", log=lambda *a, **k: None)


@pytest.mark.parametrize("failure", [(0., 10), (1., 13), (0., 0), (float("nan"), 0), (float("inf"), 0)])
def test_retry_incomplete_calibration_but_remember_numerical_rejection(calibration, failure):
    cuda, _, ensure = calibration
    cuda.sample = lambda *_: failure
    assert ensure() is None
    assert len(cuda.uploads) == 2 and cuda.open is None

    def wrong(variant, split, y):
        y[0] = 1.
        return 1., 0

    cuda.sample = wrong
    assert ensure() is None
    assert len(cuda.uploads) == 4 and cuda.open is None
    assert ensure() is None and len(cuda.uploads) == 4


def test_cache_cannot_reuse_measurements_inconsistent_with_dispatch(calibration):
    cuda, _, ensure = calibration
    lib, table = ensure()
    record = table.with_name("measurement.json")
    original = table.read_bytes()
    assert ensure() == (lib, table)
    uploads = len(cuda.uploads)
    for change in ("missing_confirmation", "silent_dispatch_change", "unknown_outcome", "foreign_device"):
        saved = json.loads(record.read_text())
        if change == "missing_confirmation":
            saved["measurement"]["measured"].pop()
        elif change == "silent_dispatch_change":
            table.write_bytes(b"12 64 1024 1 1 1\n")
            saved["table"] = hashlib.sha256(table.read_bytes()).hexdigest()
        elif change == "unknown_outcome":
            saved["outcome"] = "incomplete"
        else:
            saved["measurement"]["fingerprint"]["devices"][0]["uuid"] = "other"
        record.write_text(json.dumps(saved))
        assert ensure() == (lib, table)
        uploads += 2
        assert len(cuda.uploads) == uploads and table.read_bytes() == original, change
        assert ensure() == (lib, table) and len(cuda.uploads) == uploads


def test_architecture_conflict_does_not_publish_a_measurement(calibration):
    cuda, identity, ensure = calibration
    identity["cc"] = "80"
    assert ensure() is None and not cuda.uploads
    identity["cc"] = "90"
    identity["devices"][0].pop("uuid")
    assert ensure() is None and not cuda.uploads


def test_temporarily_changed_device_at_measurement_is_rejected(monkeypatch, calibration):
    cuda, identity, ensure = calibration
    other = {**identity, "devices": [{"uuid": "different", "cc": "90"}]}
    fingerprints = iter((identity, other))
    monkeypatch.setattr(wk, "fingerprint", lambda: next(fingerprints, identity))
    with pytest.raises(RuntimeError, match="changed during W4 calibration"):
        ensure()
    assert cuda.open is None
    assert ensure() and len(cuda.uploads) == 4
