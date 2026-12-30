"""Prevent changes in either copy window or the relative barrier order."""

import pytest

from lab.portable_gpu import dream_tensor623_order as order


def test_width_controls_keep_each_known_handshake_and_every_adjacent_change_is_vetoed():
    for k, positions in order.LAYOUT.items():
        labels = ["noop"] * order.ir.VIEW[k]
        for j, name in zip(positions, order.LABELS, strict=True):
            labels[j] = name
        assert order.schedule(k, labels) == positions
        for i in positions:
            for delta in (-1, 1):
                changed = labels.copy()
                changed.insert(i + delta, changed.pop(i))
                with pytest.raises(ValueError):
                    order.schedule(k, changed)
            for x in set(order.LABELS) | {"noop"}:
                if x != labels[i]:
                    with pytest.raises(ValueError):
                        order.schedule(k, [*labels[:i], x, *labels[i + 1 :]])
