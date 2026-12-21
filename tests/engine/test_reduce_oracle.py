"""Contract checks for the CUDA calibration interface without requiring a GPU."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from lab.portable_gpu import reduce_oracle


class NativeCall:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        return self.func(*args)


def stub(*, invalid_timing=False, invalid_tokens=False):
    selected = []

    def setter(threads, parts):
        selected.append((threads, parts))
        return 0

    def measure(source, rows, vocab, output, repeats, samples):
        assert vocab == 248320
        inputs = np.ctypeslib.as_array((ctypes.c_float * (rows * vocab)).from_address(source))
        tokens = np.ctypeslib.as_array((ctypes.c_int32 * rows).from_address(output))
        tokens[:] = -1 if invalid_tokens else inputs.reshape(rows, vocab).argmax(axis=1)
        for i in range(repeats):
            samples[i] = float("nan") if invalid_timing else i + 1
        return 1

    return SimpleNamespace(
        ironmule_reduce_set=NativeCall(setter),
        ironmule_reduce_measure=NativeCall(measure),
        selected=selected,
    )


def test_calibration_returns_each_width_with_positive_median():
    handle = stub()
    assert reduce_oracle.calibrate(handle, [(128, 16)]) == [
        {"threads": 128, "parts": 16, "rows": width, "us": 11.0} for width in (1, 2, 4, 8, 16)
    ]
    assert handle.selected == [(128, 16), (0, 0)]


@pytest.mark.parametrize(("fault", "message"), [
    ("invalid_timing", "invalid calibration timing"),
    ("invalid_tokens", "calibration argmax mismatch"),
])
def test_calibration_rejects_bad_data_and_resets(fault, message):
    handle = stub(**{fault: True})
    with pytest.raises(RuntimeError, match=message):
        reduce_oracle.calibrate(handle, [(128, 16)])
    assert handle.selected[-1] == (0, 0)
