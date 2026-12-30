"""Preserve valid widths, reject impossible backing arrays and unplanned corrections."""

import numpy as np
import pytest

from lab.portable_gpu import dream_occupancy647_coverage as review


def test_all_valid_rows_preserved_and_no_illegal_geometry_survives():
    totals = [0, 0, 0]
    for old, new in zip(review.frozen._domain(), review.domain(), strict=True):
        x, y = old[0], new[0]
        bad = x[:, 4] < 16
        totals[0] += len(y)
        totals[1] += int(bad.sum())
        totals[2] += int((y[bad, 3] == 0).sum())
        assert (
            (y[:, 4] % 8 == 0).all() and y[:, 4].min() >= 16 and y[:, 4].max() <= 2048
        )
        assert np.array_equal(x[~bad], y[~bad]) and np.array_equal(x[:, :4], y[:, :4])
        assert (
            (y[bad, 4] == 16).all()
            and (y[bad, 1] == 0).all()
            and (y[bad, 2] == 1).all()
        )
        assert (y[:, 2] <= y[:, 4]).all()
    assert totals == [81920, 512, 256]


def test_another_change_cannot_hide_behind_the_corrected_inputs(monkeypatch):
    prior = review.frozen._domain
    for target in range(5):

        def damaged(i=target):
            for x, *rest in prior():
                x[0, i] ^= np.uint32(1)
                yield x, *rest

        monkeypatch.setattr(review.frozen, "_domain", damaged)
        with pytest.raises(
            ValueError, match="changed descriptor|different allocation repair"
        ):
            list(review.domain())
