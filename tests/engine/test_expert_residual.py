"""An average cannot hide a request class without sufficient savings."""

import pytest

from ironmule.expert_residual import Residual, decompose, explain


def test_unseen_mix_can_need_more_work_than_the_training_average():
    slow = Residual(1, 1, 1, (1024, 0, 0, -128, 512, 0))
    quick = Residual(8, 0, 0, (-1024, 0, 0, 0, 0, 0))
    view = explain([quick, slow])
    assert view["issued"] == 385 and view["over"] == 1
    assert view["minimum"]["single"]["sites"] == 6
    assert view["minimum"]["both"]["sites"] == 2
    assert slow.remaining(5, 0) == 129 and slow.remaining(6, 0) == -127
    pair = Residual(0, 1, 0, (0, 0, 0, 0, 513, 0))
    assert explain([pair])["minimum"]["single"]["sites"] is None
    assert pair.minimum(True) == 2
    assert explain([quick])["next"] == "pause"


def test_overlapping_accounting_and_empty_tiles_cannot_pay_for_a_regression():
    def row(width, rise):
        old = {"issued": 400, "front": 60, "loop": 280, "tail": 60}
        new = old | {"front": 60 + rise, "issued": 400 + rise}
        return {"width": width, "parent": {"summary": old}, "trial": {"summary": new}}

    shapes = [row(w, 0 if not w else -2 if w == 9 else 4) for w in range(17)]
    histogram = {0: 500, 7: 3, 9: 1}
    r = decompose(histogram, shapes, 3, 13)
    assert (r.single, r.grouped, r.writer, r.overhead) == (3, 1, 3, 13)
    assert r.components == (12, 0, 0, -2, 0, 0)
    for count, total in [(False, 13), (3, 12)]:
        with pytest.raises(ValueError):
            decompose(histogram | {7: count}, shapes, 3, total)
    shapes[0] = row(0, -1)
    with pytest.raises(ValueError):
        decompose(histogram, shapes, 3, 13)
    shapes[7]["trial"]["summary"]["front"] += 1
    with pytest.raises(ValueError):
        decompose({7: 3, 9: 1}, shapes, 3, 13)
    with pytest.raises(ValueError):
        Residual(1, 0, 1, (0, 0, 0, 0, 1, 0))
