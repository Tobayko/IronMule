"""Permit only the actual three schedules and the first two tagged widths."""

import numpy as np
import pytest

from lab.portable_gpu import dream_tensor634_boundary as timing


def test_classification_all_live_counts_and_full_word_boundaries():
    tags = [0, 1, 2, 255, 1 << 31, (1 << 32) - 1]
    widths = [0, 1, 2, 3, 7, 8, 9, 16, 17, (1 << 32) - 1]
    for word in tags:
        x = np.array(widths, dtype=np.uint32)
        y = np.full(x.shape, word, dtype=np.uint32)
        result = timing.ir.route.parent.project(x, y)
        assert result.tolist() == [bool(word) and 1 <= v <= 2 for v in widths]


def test_refuse_shifted_missing_and_substituted_barriers():
    for k, locations in timing.LAYOUT.items():
        events = ["WaitCopy"] * timing.ir.VIEW[k]
        for j, tag in zip(locations, timing.LABELS, strict=True):
            events[j] = tag
        assert timing.schedule(k, events) == locations
        for j in locations:
            for replacement in ("WaitCopy", "Wait", "Fence", "Header", "Commit"):
                if replacement == events[j]:
                    continue
                q = events.copy()
                q[j] = replacement
                with pytest.raises(ValueError):
                    timing.schedule(k, q)
            for sign in (-1, 1):
                q = events.copy()
                q[j], q[j + sign] = q[j + sign], q[j]
                assert q != events
                with pytest.raises(ValueError):
                    timing.schedule(k, q)
