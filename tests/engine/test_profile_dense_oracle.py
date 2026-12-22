"""Dense projection CPU arithmetic, output framing and negative controls."""
import hashlib
import itertools

import numpy as np
import pytest

from lab.portable_gpu import profile_dense_oracle as dense

# Collected from the independent C++ scalar reference. No device conclusions.
REFERENCE = {
    (2, 0): "69e76d0a2aaf810e4b72ec187fa48962b82703b0e9ac1da206a48561800d372d",
    (2, 1): "cf4b79ea85dffc87f1cd301d4755d59d4a7e008dd955936a51101e5e34512de9",
    (2, 2): "0453e24ad3ce3be0599e080a8597a0f3e913b4c472056b8f5926651ecea885fa",
    (3, 0): "99377b217ebc5582c6edc7b09626dd6fecc813e0bb3756be6c2cf37f14211ced",
    (3, 1): "32a4baeedf06d5ed4f476ec31770792eee26e4dcc3cad819767cf166ef6299d5",
    (3, 2): "a5411daac34b462407bc4e5e96b5dd476a9cd53569f5fa0a6595b4c8d646d9e3",
    (4, 0): "556213aca1e12debd4d1ec83a103738dee4e221dc3578855eeb7e1ba048d8b38",
    (4, 1): "a012d01f976b2feb9ef7e3e72fbc5673556f7c52af3e8c03df3f49b860a37cd4",
    (4, 2): "27beadff4b125a09b21eb09687879b76ac21fbc48972ec5c219b40b5c16449c5",
}


@pytest.mark.parametrize(("width", "seed"), list(itertools.product(dense.WIDTHS, dense.SEEDS)))
def test_scalar_and_vector_references_match_for_all_rows(width, seed):
    data = dense.expected(width, seed)
    assert data.shape == (width, 8192) and data.dtype == "<f4"
    assert np.isfinite(data).all() and not data.flags.writeable
    raw = data.tobytes()
    assert hashlib.sha256(raw).hexdigest() == REFERENCE[width, seed]
    dense.check(raw, width, seed)
    for position in (0, 4*8191, 4*8192, len(raw)-1):
        changed = bytearray(raw)
        changed[position] ^= 1
        with pytest.raises(ValueError, match="bitwise"):
            dense.check(bytes(changed), width, seed)
    for bad in (raw[:-4], raw + raw[:4], data[::-1].tobytes()):
        with pytest.raises(ValueError, match="bitwise"):
            dense.check(bad, width, seed)
    with pytest.raises(ValueError, match="bitwise"):
        dense.check(raw, width, (seed+1) % 3)


@pytest.mark.parametrize(("width", "seed"), [(1, 0), (5, 0), (2., 0), (2, -1), (2, 3), (2, True), (2, 1.)])
def test_bad_workload_is_rejected_even_with_cached_references(width, seed):
    dense.expected(2, 1)
    with pytest.raises(ValueError, match="workload"):
        dense.expected(width, seed)


def test_reference_exercises_signed_extremes_and_nonassociative_reduction():
    x, scales = dense._values(0, 512, 0x1234)
    assert np.array_equal(np.unique(x), np.arange(-128, 128))
    assert np.unique(scales).size >= 24
    assert np.array_equal(scales.astype(np.float16).astype(np.float32), scales)
    # Each lane combines two K visits before warp 0 collects warp 1, 2, 3.
    # An early warp reduction or reassociated addition changes these rows.
    terms = np.zeros((1, 3, 2, 4, 32), dtype=np.float32)
    terms[0, 0, 0, 0, 0] = 2**24
    terms[0, 0, 1, 0, 0] = 1
    terms[0, 0, 0, 1, 0] = -(2**24)
    terms[0, 1, 0, :, 0] = [2**24, 1, -(2**24), 1]
    terms[0, 2, 0, 0, [0, 16, 8]] = [2**24, 1, -(2**24)]
    assert dense._reduce(terms).tolist() == [[0., 1., 0.]]


def test_dense_worker_is_pinned():
    assert hashlib.sha256(dense.SOURCE.read_bytes()).hexdigest() == dense.WORKER
