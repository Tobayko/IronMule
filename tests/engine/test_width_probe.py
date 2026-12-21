"""Tests for a diagnostic CUDA unit, independent of any GPU."""
import re

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import width_probe
from tests.engine.test_kernel_prior import _study


def _training():
    studies = [_study(k, fast=(256, 64), four=(256, 64)) for k in (1, 11, 21)]
    for study in studies:
        for grid in study:
            for r in grid:
                if (r["threads"], r["parts"]) == (256, 128):
                    r["us"] *= .3 if r["rows"] == 8 else .51
    return studies


def test_generated_cuda_alters_only_qualified_exact_width_and_has_no_setter():
    training = _training()
    info, sources = width_probe.generate(training)
    assert info["training_hosts"] == 3 and info["widths"] == [8] and info["shape"] == [256, 128]
    assert info["performance_evidence"] is info["serving_authorized"] is False
    assert sources == width_probe.generate(training)[1]
    assert sources["candidate"].replace(b"return rows == 8;", b"return false;") == sources["control"]
    for k, body in sources.items():
        assert info["sources"][k] == sha(body)
        assert b"ironmule_reduce_set" not in body and b"ironmule_reduce_cuda" not in body
        assert b"size_t(rows)*128*sizeof(im_key)" in body
        assert b"const int im_parts = use_probe ? 128 : 64;" in body
        assert b"im_compact_start(im_threads, im_parts," in body and b"(partial, im_parts, out)" in body
        assert set(re.findall(rb"im_compact_partial<(\d+), (\d+)>", body)) == {(b"256", b"128"), (b"256", b"64")}


def test_one_unsupportive_host_vetoes_a_synthetic_specialization():
    training = _training()
    for grid in training[-1]:
        for row in grid:
            if (row["threads"], row["parts"], row["rows"]) == (256, 128, 8):
                row["us"] *= 1.65  # smaller than two percent improvement
    proposal, sources = width_probe.generate(training)
    assert not proposal["widths"] and not sources


@pytest.mark.parametrize("shape,widths", [
    ([256, 128], [3]), ([256, 128], [8, 8]), ([256, 128], [8, 4]),
    ([256, 128], [True]), ([256, 128], ["8"]), ([256, True], [8]),
    ([256, 129], [8]), ([256, 128, 1], [8]), ([256, 128], [8.0]),
])
def test_unbounded_input_is_rejected_before_render(shape, widths):
    with pytest.raises(ValueError):
        width_probe._unit(shape, widths)
