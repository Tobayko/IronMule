"""Do not confuse unused expert slots with evidence or lose real zero bytes."""

import pytest

from ironmule import expert_plane_index as catalogue


def test_sparse_index_needs_both_call_histories_before_diagnostic_matching():
    empty = (catalogue.ZERO,) * 2
    data = tuple(
        (catalogue.sha(bytes([i])), catalogue.sha(bytes([255 - i]))) if i else empty
        for i in range(256)
    )
    left = (tuple(2 * int(i < 8) for i in range(256)),)
    right = (tuple(2 * int(0 <= i <= 5 or i in (7, 8)) for i in range(256)),)
    truth = {str(i): list(data[i]) for i in catalogue.touched(right)}
    cache = tuple(data[i] if i < 8 else empty for i in range(256))
    proof = catalogue.audit(data, cache, truth, left, right)
    assert proof["counts"] == {"both": 7, "primary": 1, "secondary": 1, "unused": 247}
    assert catalogue.match(proof, 0) == 0
    assert catalogue.match(proof, 6) == 4
    assert catalogue.match(proof, 8) == 4
    assert catalogue.match(proof, 255) == 7
    assert catalogue.match({"common": [2, 6]}, 4) == 2
    with pytest.raises(ValueError):
        catalogue.match({"common": [3]}, 4)
    for i, wrong in ((1, empty), (6, data[7]), (8, data[8]), (255, data[255])):
        with pytest.raises(ValueError):
            catalogue.audit(
                data, cache[:i] + (wrong,) + cache[i + 1 :], truth, left, right
            )
    for fault in (
        truth | {"8": list(empty)},
        truth | {"9": list(empty)},
        truth | {"4": truth["4"][::-1]},
        {k: v for k, v in truth.items() if k != "0"},
    ):
        with pytest.raises(ValueError):
            catalogue.audit(data, cache, fault, left, right)
    with pytest.raises(ValueError):
        catalogue.audit(data, cache, truth, right, left)
    with pytest.raises(ValueError):
        catalogue.touched(((16,) + (0,) * 255,))
